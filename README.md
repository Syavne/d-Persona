# d-Persona

A minimal terminal chat UI (Rust + ratatui) for talking to an OpenAI-compatible
agent: a scrollable message history, an input line, a throughput and cache footer, an
F1 help screen, an F2 configuration screen, an F3 character picker, an F4 persona screen,
and an echo placeholder used when the base URL is cleared.

Each committed turn in the history is its own block: the actor label captured when
that turn was committed (`You`, `Persona`, `system`, `summary` — the first two are
the names you set, a character in play lends its own, and the last two follow the
interface language) on its own colored line, its message wrapped below it, and a
blank line between turns. Renaming an actor or changing the interface language does
not rewrite the labels of earlier turns. The colors are a dark ANSI palette — bold labels (cyan for you,
green for the agent, dim for system notices and recaps) over your terminal's own
background, which the app never paints over. The box you type in is marked by its
frame instead of a background: rounded corners, and while it takes your keystrokes
a cyan edge — the same cyan as your own label — that falls back to the ordinary dim
frame whenever the configuration, characters, persona, or help screen is open.

## Install

Install from a local checkout:

```sh
cargo install --path . --locked
```

From a public Git checkout, select the release tag you want:

```sh
cargo install --git https://github.com/Syavne/d-Persona --tag v0.1.1 --locked
```

Install the current release from crates.io:

```sh
cargo install d-persona --locked
```

Cargo installs the executable in `~/.cargo/bin`; make sure that directory is on your `PATH`.
The crate requires Rust 1.85 or newer. `cargo install` compiles from source rather than
downloading a prebuilt binary.

`cargo install` does not copy character cards into your working directory. The crate carries
the tracked sample cards for its tests, but at runtime d-Persona looks for an `agents` or
`characters` directory in the current working directory; set `DP_CHARACTERS_DIR` to use another
directory.

## Run

From a checkout, run:

```sh
cargo run
```

Or run the installed `d-persona` executable.

## Docker

Images are published to `ghcr.io/syavne/d-persona` on every push to `master`
(`latest` and a short commit tag) and on `v*` tags (semver tags). Each tag is a
multi-architecture manifest for `linux/amd64` and `linux/arm64`; Docker selects
the matching image for the host:

```sh
docker run --rm -it \
  -v "$PWD/characters:/home/app/characters:ro" \
  ghcr.io/syavne/d-persona:latest
```

The image is a statically linked musl binary on a `scratch` base (about 10 MB),
with only the CA bundle beside it. `-it` is required: the app reads keys from a
terminal and exits without one. The image carries no character cards — mount
the directory as above or set `DP_CHARACTERS_DIR`. All `DP_*` settings work as
environment variables (`-e`). `DP_SESSION_FILE` and `DP_EXPORT_FILE` need a
writable mount, and files are written by UID `10001`.

## Configuration

The sixteen settings the **F2** screen edits all have defaults, so no environment variable
is required: a run with nothing set talks to `http://localhost:9931/v1` with the model
`Local`, labels the two actors `You` and `Persona`, and takes characters from an `agents` or
`characters` directory in the working directory — in that order, whichever is there first.
Press **F2** at any time to edit them; a change takes effect on the next request, and a
directory typed into the characters-dir row turns the **F3** picker on without a restart —
provided the directory is there to pick from.

Blank settings keep their documented defaults, and an explicit `DP_CONTEXT_LIMIT=0`
remains unlimited. An invalid non-blank context limit, language, or portrait value is
rejected: startup prints a localized error to stderr and exits non-zero before the
terminal starts. An invalid F2 draft stays open on the offending row with a localized
notice while the live configuration and backend remain untouched; **Esc** still cancels.

| Variable | Default | Meaning |
| --- | --- | --- |
| `DP_BASE_URL` | `http://localhost:9931/v1` | OpenAI-compatible base URL. Clearing it — here or on the F2 screen — makes the echo placeholder answer instead (e.g. `http://localhost:11434/v1` for Ollama). |
| `DP_MODEL` | `Local` | Model name sent to the endpoint. |
| `DP_API_KEY` | empty | Bearer token. The `Authorization` header is omitted when empty. |
| `DP_STREAM` | on | Stream responses via SSE; set to `0`, `false`, `off`, or `no` to disable (OpenAI agent only). |
| `DP_CONTEXT_LIMIT` | `0` | Token budget for a request — turns, recap and character card together, measured the way the endpoint measures once it reports usage; set a positive token count to enable auto-summarizing at 80%; `0` leaves the context unlimited. When the endpoint reports the model's own context window, the smaller of that window and this limit is what the budget follows. Tiny positive budgets disable recap safely; zero endpoint-reported window fields are ignored, while `0` here remains unlimited. |
| `DP_USER_NAME` | `You` | The name the history shows as the author of your turns, and the value `{{user}}` expands to in a character's text. Surrounding blanks are trimmed; a value that is blank here, or a row cleared on the F2 screen, falls back to `You` rather than leaving the turn unlabeled. A Me card in the characters directory names you instead: its own name outranks this value, and while one is in play the **F2** screen has no `Your name` row at all — what the setting holds is kept, just not edited there. |
| `DP_AGENT_NAME` | `Persona` | The name the history shows as the author of the agent's turns while it plays itself. A character selected on the **F3** screen replaces it with the character's own name — which is also what `{{char}}` expands to — and choosing `(none)` gives this name back. Blank falls back to `Persona`. |
| `DP_CHARACTERS_DIR` | `agents` or `characters`, whichever the working directory holds | Directory of character cards for the **F3** screen — a TavernCard `.json`/`.png`, or a `.md` file whose whole body is the personality and whose name is the file name without the extension. Unset or blank at startup takes the first of `agents` and `characters` found in the working directory; a same-named file does not count. Nothing of either name there, or a row cleared on the **F2** screen, leaves the feature off. A path committed on **F2** turns it on only if that directory exists: one that doesn't
turns the **F3** key off and says so in the chat, while the row keeps its text so the typo
is there to fix. A relative path resolves against the working directory. Cards use **path identity**. Files sharing a case-folded stem still collapse into one
card — `.png` first, then `.json`, then `.md` — because SillyTavern exports one card in
two containers and only the `.png` carries its picture. Equal-rank candidates sharing
that stem use the lexicographically smaller path as a deterministic tie-break. Duplicate
display names remain distinct cards, and picker selection and the active `*` marker use
the card path rather than its name. A card whose file is named `Me` is read like any other but is
never offered on **F3**: it says who you are rather than being someone to talk to, and its
name and description ride in every request. The standard a card follows is in [docs/CARDS.md](docs/CARDS.md). |
| `DP_LANG` | `auto` | Interface language: `auto`, `en-US`, or `es-MX` — the labels, hints, popup titles, and system notices the app speaks. `auto` reads the run's locale once at startup (`LC_ALL` over `LANG`): an `es`-prefixed locale picks Mexican Spanish, and anything else — including no locale at all — English. Committing a language that actually changes what is on screen opens a fresh conversation, the way choosing a character does; an agent asked to answer in another language keeps answering in it, because the request says so. |
| `DP_PORTRAIT` | `braille` | How a card's picture is drawn behind the history: `braille` (each cell a 2 by 4 dot pattern, the art sampled at eight times a single glyph's resolution and dithered so one dim color still shows shading), `blocks` (one block glyph per cell, the watermark this app drew before braille), or `off` (no picture). The picture is a watermark either way: it paints only cells the text left blank and never a background. A Me card's own picture stands in the column's lower-left corner, facing the character's in the lower right; where the two reach the same cell, the character's is what you see. The row cycles with **←**/**→** on F2. A blank value keeps `braille`; an invalid
non-blank value is rejected by the startup/F2 validation described above rather than
silently changing the rendering. |
| `DP_CONNECT_TIMEOUT_MS` | `10000` | Connect timeout in milliseconds — the time allowed to establish the connection. A positive decimal in `1..=86400000`; blank keeps the default, and zero, negative, non-numeric, or over-range values are rejected. |
| `DP_READ_TIMEOUT_MS` | `60000` | Read timeout in milliseconds — the time allowed to wait for response data. Same bounds and blank rule as the connect timeout. |
| `DP_PLAIN_TIMEOUT_MS` | `300000` | Total deadline in milliseconds for a non-streaming request. Same bounds and blank rule as the connect timeout. |
| `DP_RETRY_POLICY` | `off` | `off` or `bounded`. `bounded` retries at most once on HTTP 429/503 carrying a numeric `Retry-After` of at most 30 s, decided from the headers before any body text is read; it never retries after a delta has arrived, on a transport error or timeout, or while `off`. |
| `DP_SESSION_FILE` | empty | Opt-in path to a v1 JSON session file holding only the committed conversation — user, agent, and summary messages with role, text, captured actor label, and typed parts; system notices and settings are excluded — written atomically at mode `0600`; the configured API key is redacted from captured copies before saving, and files over 32 MiB are rejected on read or write. Blank is off; a malformed or unsupported-version file is left untouched and persistence is disabled for the run. |
| `DP_EXPORT_FILE` | empty | Opt-in path **Ctrl-E** writes the committed conversation to as plain Markdown, atomically at mode `0600`; untrusted blocks use a dynamic fence and the configured API key is redacted from captured copies. Blank shows a notice and writes nothing. |

The full contract — how a blank value is read, how a base URL is normalized, what the F2
draft does when you press Enter, which card fields the persona is composed from, which
card text rides beside it in every request, how the request itself is built, and how the
token budget decides what a recap replaces — is in
[docs/CONFIGURATION.md](docs/CONFIGURATION.md).

## Footer

The last row carries the `<F1> help` hint at the lower left and the throughput, cache and
token readouts at the lower right, e.g.
`23.4 tok/s · avg 19.8 tok/s · cache 25% · tok 2060`: the rate of the reply now streaming,
the same measurement folded over the whole session, the prompt-cache hit rate the server
reports, and the total tokens it reported for the last reply. An `N/A` means nothing has
been measured yet, or the endpoint reports nothing at all. On a row too narrow for the hint
and the readouts together, the hint drops and the readouts never move.
[docs/METRICS.md](docs/METRICS.md) gives each figure's exact window and the cases where
it is withheld.

## Keyboard

- **F1** opens the help screen: every key the app defines, grouped by where it acts.
  **Up**/**Down** scroll one display line, **PageUp**/**PageDown** half a screen, **Home**
  jumps to the first line, and **Esc** or a second **F1** closes it. Help opens over any
  other screen, and closing it returns there unchanged. Some terminals reserve **F1** for
  their own action — Terminator opens its manual — so **Shift-F1** opens the same screen
  there.
- Type, then **Enter** to send; blank input is ignored. A message sent while a reply
  is still streaming is queued and sent after that reply finishes, so answers always
  land in the order the questions were asked.
- **Ctrl-J** always inserts a newline; **Shift-Enter** does so when the terminal
  reports it. Bracketed paste inserts literal text at the caret, normalizing CRLF/CR
  to newlines; the composer can grow to show multiline input while keeping the caret
  visible.
- **Left**/**Right** move the composer caret, **Backspace** deletes before it, and
  **Esc** clears the input.
- **Up**/**Down** scroll the history one line; **PageUp**/**PageDown** scroll half a
  screen; **Home**/**End** jump to the top/bottom. The **mouse wheel** uses the same
  line-scroll path in chat, help, and persona text views; F2 and the character picker
  remain keyboard-only. With mouse capture active, hold Shift (or your terminal's
  selection override) to select and copy text natively.
  Once the conversation outgrows the history box, its right edge carries a thumb: it shortens
  as the history grows, lengthens when you make the window taller, and slides as those keys
  move the view. It marks where the view is; the keys do the scrolling.
- **F2** opens the configuration screen (**Tab**/**Shift-Tab**/**Up**/**Down** walk the rows,
  **←**/**→** move the caret on typed rows and toggle Stream or cycle Language, Portrait,
  and Retry policy, **Enter** applies, **Esc** or a second **F2** cancels). Long values scroll
  with the caret horizontally; pasted line breaks become spaces in these single-line
  fields.
  Committing a new interface language opens a fresh conversation, like choosing a
  character does; the other rows take effect where they are used. **Enter** applies
  only valid drafts: an invalid row stays open with a localized error and no live
  config/backend/epoch change. Entering echo mode reports the placeholder note once,
  not again on an unrelated rebuild.
- **F3** opens the character picker, offered only while the configured character
  directory exists — from `DP_CHARACTERS_DIR`, from an `agents`/`characters` directory
  found at startup, or from the **F2** screen: **Tab**/**Shift-Tab**/**Up**/**Down** walk the
  entries, **Enter** selects, and **Esc** or a second **F3** closes without changing anything.
  `(none)` on the card list clears the character, and a card named `Me` is never on that
  list — the scan keeps it aside to describe you to the others. A card with nothing to choose commits
  at once, which is what a `.md` persona — named after its file — always does. A card
  that offers scenarios steps to its scenario list: `(none)`, then each scenario the card
  offers. A card that offers two or more openings then steps to its opening list: the
  card's own opening message first, then its alternate openings, one row apiece and no
  way-out row. The scenario chosen on the first step still rides in the persona prompt,
  and the opening chosen on the second starts the fresh conversation as the character's
  own first message, above your first line — both stand. A card with several openings
  always opens with one of them; a card with exactly one uses it without asking, and
  `(none)` on the scenario list puts no scenario in play. A card's text expands
  `{{char}}` to the character's name and `{{user}}` to your name, in the prompt and in
  what the picker and persona screens show. **Left** goes back one step —
  from the openings to the scenarios when that list was shown, and from the scenarios to
  the cards — and **Esc** cancels. Selecting a different character (or `(none)`) opens a
  fresh conversation: the history is cleared and any in-flight or queued reply is
  dropped.
  A character whose card carries a picture — a `.png` card, or a `.json` card with an
  `art` or `extensions.art` field — is drawn behind the history in its lower-right corner,
  never over the words: braille dots at eight times the resolution of a single glyph by
  default, the older block-glyph watermark as `blocks`, or nothing as `off`
  (`DP_PORTRAIT`, and the last row on **F2**). A Me card with art of its own is drawn the
  same way in the column's lower-left corner, and the character's picture takes any cell
  the two overlap, because it is painted first.
- **F4** opens the persona screen: the character already in play, shown in full, offered
  only while one is. **Up**/**Down** scroll one display line, **PageUp**/**PageDown** half a
  screen, **Home** jumps to the first line, and **Esc** or a second **F4** closes it —
  nothing on that screen changes anything, and the card's closing ask appears there as its
  own `After the conversation` section.
- **Ctrl-X** stops the reply being generated; text already on screen is kept. Stopping a
  reply is not a request failure, so nothing goes back to the input line.
- **Ctrl-E** exports the committed conversation to the Markdown file set by `DP_EXPORT_FILE`
  (the Export file row on **F2**), in message order under their captured actor labels, with
  reasoning and tool-call data as labelled blocks and tool calls marked not executed. Actor
  labels and tool names are one-line escaped text, and every untrusted block has a dynamic
  fence sized beyond its backtick runs. The write is atomic and mode `0600`, redacts the
  configured API key from captured copies, and with no export path set it shows a notice and
  writes nothing.
- Type `quit` and press Enter, or press **Ctrl-C**, to exit.

While a request is in flight the UI stays responsive and shows ` · (waiting...)` until
the reply's first tokens land and ` · (streaming...)` from then on;
request errors never crash the app, they appear as system notices. A request that fails
having produced no text puts your message back in the input line so you can press
**Enter** and try again; when that isn't possible the message stays in the history and
the notice says so. A reply that failed part-way keeps the text already on screen. Whitespace-only successful
or streamed content is treated as an empty reply, without rewriting valid internal
whitespace. SSE `length` and `content_filter` finish reasons produce localized visible
notices; delta+usage, multiline events, `[DONE]`, and EOF are decoded without dropping
accounting. Interactive card scans run as tracked background tasks, and a changed Me
profile rebuilds the agent for subsequent requests without erasing history or metrics.

A context refusal can trigger at most one forced recap: explicit context signatures on
statuses other than `401`/`403`/`429`, a `413` at the estimated ceiling, or a `400`/`422`
at that ceiling with structured context evidence. Auth and rate-limit failures never
recap, and a status-only `400`/`422` is not enough. A forced recap is committed only
after a successful non-empty retry. A lone oversized turn gets a **request-only** bounded
middle trim with a marker and localized notice; stored history is unchanged, and if the
trimmed copy still cannot fit, the existing visible error path is used. Replies from an
old backend epoch may settle their visible turn but cannot update the new generation's
usage, window, metrics, or recap. Three recaps in a row that fail stop the attempts until a setting is changed, so
one broken summarizer does not fail every send, and the notice says which two settings are
worth changing.

## Documentation

- [docs/CONFIGURATION.md](docs/CONFIGURATION.md) — settings and defaults, the F2 screen,
  character cards and the persona, the F4 persona screen, endpoint behavior, token
  accounting, recaps, and when a reply fails.
- [docs/CARDS.md](docs/CARDS.md) — the character card standard: how a `.png` card embeds its
  `chara_card_v2` JSON in a `chara` chunk, the fields that standard has, and how our `.md`
  profiles map onto them.
- [docs/METRICS.md](docs/METRICS.md) — the throughput, cache and token figures in the footer.
