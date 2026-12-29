# d-persona

Terminal chat UI (Rust + ratatui) for OpenAI-compatible AI agents. Binary crate, edition 2024.

## Commands (authoritative gate — run in this order)

```sh
cargo fmt --check                                  # formatting gate
cargo build                                        # must finish with 0 warnings
cargo clippy --all-targets -- -D warnings          # lint gate
cargo test                                         # loop + state tests (TestBackend, no TTY, no sleeps)
```

The full gate above is the only repo-wide entry point; single-crate scope.
Cargo 1.100 warns on unused dependencies — every declared dep must stay referenced.
`cargo test` also compares the screen snapshots in `src/snapshots/`; they never rewrite
themselves, so a deliberate change to a screen is read as a diff first and then blessed
with `INSTA_UPDATE=always cargo test --bin d-persona ui::tests::screens`.

## Toolchain

- `rust-toolchain.toml` pins `channel = "stable"` (rustfmt + clippy components).
- rust-analyzer is installed globally; LSP diagnostics work on `.rs` files.

## Layout

Every file carries its own reasoning in `///` and `//` comments — read the file before
changing it. Only the contracts that are expensive to recover from one read are listed here.

- `src/main.rs` — terminal lifecycle and `event_loop`, generic over `ratatui::backend::Backend`
  with an injected event `Stream`: tests inject `TestBackend` + a finite synthetic key stream.
  `handle_key` is a pure function of (app, key) returning a `KeyOutcome`; the loop alone does I/O.
- `src/app.rs` — all chat state, no I/O. `actor_label(role)` is the only place an actor name is decided.
- `src/config.rs` — `Config` with its defaults and `Config::from_env`, `Field`, and the
  `ConfigScreen` draft the F2 screen edits. The variable contract itself is in docs, not here.
- `src/lang.rs` — the interface languages: `Lang` (`auto`/`en-US`/`es-MX`), one `Texts` struct
  holding every string the interface says (plain `&'static str` fields, plus the help
  screen's static key/action sections), and one `const` table per
  locale, so a missing translation is a compile error. `Config::texts()` picks the table;
  `auto` reads the locale only in `Config::from_env`. Templates carry positional `{}` holes
  filled by `lang::fill` (the tables are data, so `format!` cannot take them); the `Texts`
  field comments fix each call site's argument list, and the en-US bytes are pinned by tests.
- `src/character.rs` — TavernCard files and Markdown personas on disk and the persona they
  compose; `scan_characters(dir)` returns a `CardScan`. A card also carries its art as bytes:
  a `.png` card's own file, a `.json` card's base64 `art` field, nothing for a `.md` persona.
- `src/portrait.rs` — a card's art reduced to a `Portrait`: decoded once, downsampled to a
  grid, and asked per cell for its block glyph or its braille pattern and per area for the
  cell count that fits it. Pure; art that will not decode, or is past the pixel cap, is
  simply no portrait. Which of the two a cell gets is the `PortraitMode` in `src/config.rs`.
- `src/agent.rs` — `Agent` trait (object-safe, boxed `Send` future); `build_agent(&Config, persona)`
  yields `OpenAiAgent` or `EchoAgent`. The persona is prepended as the leading system message of
  every request, so it never enters `App::history` and compaction cannot drop it.
- `src/ui.rs` — pure `render(&App, &mut Frame, Instant)`: history, config popup, characters popup, persona popup, help popup, footer.
- `src/theme.rs` — the palette as `role_label`/`role_content`/`chrome()` styles; ANSI-16
  foregrounds only, never a background (the terminal owns the background).

## Dependency policy

- Cargo.toml versions are frozen at their scaffold values: ask before adding or removing a
  dependency or feature flag; ratatui unstable-feature flags are off-limits without a decision.
- ratatui 0.30's API differs from 0.2x (`frame.area()` not `size()`); verify from the vendored
  source in `~/.cargo/registry/src/*/ratatui-*/` or context7 — never from memory.

## Docs — read them before editing what they cover

- Name every file in `docs/` UPPERCASE with a lowercase extension — `CONFIGURATION.md`,
  not `configuration.md`, the way `README.md` and this file are named. Add no other case:
  the filesystem is case-sensitive, so a mismatched link resolves on macOS and breaks here.
- [docs/CONFIGURATION.md](docs/CONFIGURATION.md) — before touching `src/config.rs`,
  `OpenAiAgent::wire_messages`, or the recap/compaction logic in `src/app.rs`.
- [docs/METRICS.md](docs/METRICS.md) — before touching the throughput/cache measurement in
  `src/app.rs` or the footer in `src/ui.rs`.
- [docs/CARDS.md](docs/CARDS.md) — before touching `src/character.rs`, the card fields in
  `src/app.rs`, or anything under `characters/`: the TavernCard standard, the `chara` chunk a
  `.png` card carries, and the `chara_card_v2` field list our cards are held to.
- User-visible behavior is documented in [README.md](README.md) and `docs/`, never restated here.

## Conventions

- No `unwrap()`/`expect()` outside `#[cfg(test)]`; agent/input errors surface as `Role::System` messages, never crashes.
- Tests: pure functions, state transitions, and the event loop end-to-end through `TestBackend`
  and an injected key stream. No real TTY, no fixed sleeps, and assertions key off state committed
  synchronously in key handling, never async-reply timing.
- Screen snapshots (insta + `TestBackend`) live in `src/snapshots/` and are built in
  `ui.rs`'s `tests::screens` module: one whole screen per file, name-tagged with size and
  locale, always a pinned `Lang` (never `Auto`, which reads the environment locale) and
  never a screen that has measured anything, so the injected `Instant` cannot reach the
  frame. Only cell symbols are compared — the single exception is the selected row of a
  popup, which carries style and no glyph, asserted by `reversed_row`.
- Never run the TUI on the agent session's own terminal: it resolves `/dev/tty` and takes raw mode
  and keystrokes from it, and `cargo run` does exactly that. Give the child its own PTY on a private
  tmux socket — `tmux -S /tmp/dp-smoke.sock new-session -d -x 100 -y 30 ./target/debug/d-persona`,
  drive it with `send-keys`, read the screen with `capture-pane -p`, then `kill-server`. To keep
  that run off the network, clear the Base URL row on the F2 screen (Enter applies): a blank
  `DP_BASE_URL` environment value never overrides the default endpoint.
- rustfmt is the style authority; do not hand-format.
