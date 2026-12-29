# Configuration, endpoints, and the token budget

The variable table lives in [README.md](../README.md#configuration). This is the full
contract: how a value takes effect, what the F2 screen does, how a request is built,
and how the token budget and its recaps behave. `src/config.rs` owns the settings and
their defaults; `src/character.rs` owns the character cards; the persona and the recap
reach the wire through `OpenAiAgent::wire_messages`.

## How a value takes effect

A variable overrides its default only when it holds something other than blanks. A base
URL is normalized before use: surrounding whitespace and trailing slashes are dropped,
so `http://localhost:11434/v1/` reaches the same endpoint as `http://localhost:11434/v1`.

Blank values keep their documented defaults, and an explicit `DP_CONTEXT_LIMIT=0` is
unlimited. Invalid non-blank context-limit, language, and portrait values are errors,
not silent fallbacks. At startup the app prints a localized error to stderr and exits
non-zero before terminal setup. On F2, an invalid draft keeps the screen open on the
offending row with a localized notice; the live config, agent, epoch, and history stay
untouched, and **Esc** still cancels the draft.

The character directory rides in `Config` with the rest. The row
holds the path exactly as typed, a blank row is the off state rather than a fallback, and a
relative path resolves against the working directory. Before the run starts, an unset or
blank `DP_CHARACTERS_DIR` is filled in from the working directory: the first of `agents` and
`characters` that is a directory becomes the setting, in that order, so the found directory
appears on the row where it can be seen and changed instead of staying a hidden default. A
file of either name is not a directory, and when neither name is one the setting stays blank.

Committing the draft asks the disk
whether that path is a directory — only the event loop does I/O, so the check is there and
not in the settings: a path that is one offers **F3**, and a path that is not turns the key
off and leaves a system notice naming it. The row keeps its text either
way, so the typo is still there to correct, and a corrected row is confirmed by its own
commit.

The language setting decides which words the interface itself says — the labels, hints,
popup titles, footer, and system notices — from two static tables, English (US) and Mexican
Spanish (`src/lang.rs`). `DP_LANG` takes `auto`, `en-US`, or `es-MX`; so does its row. A blank
value keeps the startup default, while an invalid non-blank value is rejected by the
shared startup/F2 validator instead of silently becoming `auto`. `auto` resolves once, at startup, from the run's
locale: `LC_ALL` over `LANG`, an `es`-prefixed locale landing on Spanish and anything else —
a blank, a locale with no table, no locale at all — landing on English. Nothing after
startup reads the locale again, which is what keeps a later `auto` a stable choice rather
than a re-roll. A committed language that speaks a different table than the one on screen —
`auto` settling where it already lands counts as no change — opens a fresh conversation,
the way choosing a different character does: what the previous language said is cleared,
any reply still being generated or queued is dropped, and the commit's own notice is the
first line of the new conversation, already in the new language. The setting's code (`auto`,
`en-US`, `es-MX`) is never translated, so a notice in either language names the row's value
the same way.

The portrait setting decides how a card's picture is drawn behind the history: `braille` —
the default — splits each cell into a 2-by-4 dot pattern, sampling the art at eight times
the resolution a single glyph allows and dithering the dots, so one dim foreground still
shows shading; `blocks` keeps the one-glyph-per-cell watermark the app drew before braille;
`off` draws no picture. `DP_PORTRAIT` takes those three tokens and so does its row. A
blank value keeps `braille`; an invalid non-blank value is rejected rather than silently
changing the rendering. It is a
rendering choice and nothing else: committing it needs no fresh conversation and no new
request, because the next frame already uses it. What the picture itself is, and where it
is drawn, is under Characters.

The three timeouts and the retry policy govern how a request is waited on.
`DP_CONNECT_TIMEOUT_MS` (default `10000`) is the time allowed to establish the connection,
`DP_READ_TIMEOUT_MS` (default `60000`) the time allowed to wait for response data, and
`DP_PLAIN_TIMEOUT_MS` (default `300000`) the total deadline for a non-streaming request;
each is a positive decimal number of milliseconds in `1..=86400000`, a blank keeps the
default, and a zero, negative, non-numeric, or over-range value is rejected by the same
startup/F2 validator as the context limit. `DP_RETRY_POLICY` takes `off` (the default) or
`bounded`, and its row cycles the two tokens. `bounded` retries a chat or recap request at
most once, and only on HTTP 429 or 503 carrying a numeric `Retry-After` delta-seconds value
of at most 30 s — a decision made from the status and headers before any response body text
is read. An HTTP-date `Retry-After`, a missing or invalid one, a negative delay, or a delay
above 30 s skips the retry with a visible notice; once any body text or delta has arrived,
or on a connect/read/plain timeout or other transport error, there is no retry. Scheduling a
retry and skipping an eligible one are each announced as localized system notices.

The two paths are opt-in and write conversation files only when configured.
`DP_SESSION_FILE` names a v1 JSON session file and `DP_EXPORT_FILE` the Markdown file
**Ctrl-E** writes; both are typed F2 path fields, both default to blank — off — and neither
ever holds a setting, a persona, or a character; the configured API key is redacted from
captured copies. The session file's format and cadence, and the export's behavior, are
under Session persistence and export. The rule is simple: session and export paths must differ
after surrounding blanks are trimmed, existing symlinked components are resolved before
`.` and `..` are applied (so `..` after a symlink follows the link target), and a
not-yet-created suffix is normalized lexically; blank paths never collide. Startup and F2
reject an alias, and both the export and session write boundaries check it again so
neither output can overwrite the other.

## The F2 screen

F2 opens a popup editing a draft copy of the live settings:

- **Tab**/**Up**/**Down** move between the fields, **Shift-Tab** walks back.
- Typing inserts at the selected field's caret; **Backspace** deletes before it.
- **Left**/**Right** move the caret on typed rows; they toggle `Stream`, cycle
  `Language` through `auto`, `en-US`, and `es-MX`, cycle `Portrait` through
  `braille`, `blocks`, and `off`, and cycle `Retry policy` through `off` and
  `bounded` on those rows.
- The value scrolls with the caret horizontally when it is longer than the row.
  Bracketed paste inserts at the caret and turns line breaks into spaces in these
  single-line fields. The mouse wheel is ignored here; F2 remains keyboard-only.
  With mouse capture active, hold Shift (or the terminal's selection override) to
  select and copy text natively.
- **Enter** applies valid changes and closes; an invalid row stays open on that row with
  a localized error and no live config/agent/epoch change. **Esc** or a second **F2**
  drops the draft.

The API key row shows the credential masked, and typing there replaces it rather than
appending to it. The `Your name` row is not drawn at all while a Me card that carries a
name of its own is in play: the popup closes one row earlier, the caret steps over the
field instead of stopping on it, and the draft still holds the name the settings carry, so
committing any other row cannot overwrite it and the name comes back with the card gone.
The characters-dir row names the directory the **F3** picker reads from:
clearing it
turns the **F3** picker off, and so does a path that turns out not to
be a directory — that one also leaves a notice naming the path. Changing the row while a
character is in play only repoints the picker: the character keeps playing and the
conversation stands.

Enter commits a valid draft: the App pushes a one-line system notice naming the values now
in use — the two actor names, the character directory, the language, and the portrait
rendering included — in the language now in force, and the API key reported as set or unset
only, never printed. The event loop builds the candidate `Arc<dyn Agent>` from the pending
draft before installing the config/agent/epoch pair; a failed candidate leaves the old pair,
epoch, and history untouched and reports a localized error. A reply already in flight keeps
the agent it started with — except across a language switch, where the conversation itself
has been wiped and that reply goes with it. Entering echo mode reports the existing
placeholder note once, not on unrelated rebuilds. F2 edits live for the running session
only — the settings themselves are never written to disk — while the optional session and
export paths write conversation files, and only when configured, so the environment is the
starting point of the next run.

## Session persistence and export

Persistence is opt-in and conversation-only. `DP_SESSION_FILE` names a v1 JSON file and
`DP_EXPORT_FILE` the Markdown file **Ctrl-E** writes; both are typed F2 path fields, both
default to blank — off — and the app writes neither unless a path is configured. A session
file holds only the committed conversation messages in order — user, agent, and summary
entries, each with its role, text, the actor label captured when the turn was committed,
and its typed parts when it carried any — under `{"version":1,"messages":[…]}`. System
notices are status text and are neither saved nor exported. The configured API key is redacted from captured copies of message content, actor labels, reasoning, and tool-call
ids, names, and arguments before either file is written; the in-memory conversation is
unchanged. No notice, log, or export ever prints the key either.

The file is loaded once at startup, after the config and self-card setup and before the
terminal loop, so a saved conversation is on screen when the run begins. A path that does
not exist starts empty and the file is created only on the first saved history mutation. A
malformed file, one over the 32 MiB read ceiling, one declaring a version this build does not
read, or one carrying an unknown role is rejected: the file is left untouched, a localized
notice goes into a fresh history, and persistence is disabled for the rest of the run.
Unknown extra fields are ignored, so a file written by a future v1-compatible build still
loads.

Saving happens in the event loop after a committed conversation mutation only — a dispatched
user turn, a finalized reply or error, a canceled reply that kept partial text, a compaction
commit, or a fresh-conversation wipe — never per streamed delta or system notice. Each write
goes to a unique temp file in the target's own directory, created mode `0600`, synced, then
renamed over the target, so a failure at any step leaves the prior file intact and emits one
localized notice until the path changes or a write succeeds; a write that would exceed the
32 MiB session ceiling is rejected the same way, leaving the prior file intact, and the
parent directory must already exist. A successful fresh-conversation wipe writes only the
new conversation (an opening
when one is seeded), so a restart cannot resurrect the old conversation. Committing a
different session path never loads or overwrites an unrelated file: if the new target exists
and is not the file this run owns, persistence pauses with a notice and resumes only when the
target is missing, empty, or the owned path; clearing the path turns saving off while keeping
the loaded history in the current process.

**Ctrl-E** exports the committed conversation (system notices excluded) to the export path
as plain Markdown, in message order under their captured actor labels, with reasoning and
tool-call parts following as labelled fenced blocks and tool calls marked not executed.
Actor labels and tool-call names are normalized to one line with Markdown and control
characters escaped. Every untrusted text block — message content, reasoning, and tool-call
id/arguments — uses a dynamic fence at least one backtick longer than the longest backtick
run inside it, so injected headings and fences cannot change the document structure. The
write is atomic and mode `0600`, replaces the target, and redacts the configured API key
from captured copies; with no export path set it shows a localized notice and writes nothing,
and an export error leaves the prior file intact. Both
files are plain local text created mode `0600`, but a conversation can itself contain
sensitive pasted content beyond the configured key, and that content is not scrubbed, so
the mode protects the file from other users, not the content from what is in it.

## Characters and the persona

The cards are scanned every time the F3 screen opens, from the directory the run confirmed —
at startup or on the last commit — so a card added mid-session shows up. A scan that came up
short — a directory removed after it was confirmed, cards that failed to parse — becomes one
system notice rather than a silent empty picker. Interactive scans are tracked tasks in the
event loop, so input, drawing, and replies continue while directory I/O runs; results from
an older scan generation are ignored. If a scan changes the Me card/profile, the candidate
agent is rebuilt before the card is installed, preserving conversation history and session
metrics while clearing the prompt anchor and advancing the backend epoch.

Cards use **path identity**. Files sharing a case-folded stem — the name without its
extension, compared regardless of case — still collapse into a single card before any of
them is parsed, and the extension decides which one survives: `.png`, then `.json`, then
`.md`. SillyTavern exports one card in both containers and only the `.png` carries its
picture, so the winner is chosen by the container rather than by whether it happened to
parse: a `.png` whose `chara` chunk is corrupt is reported as a broken card and its readable
`.json` twin is not used in its place. Equal-rank candidates sharing that stem use the
lexicographically smaller path as a deterministic tie-break. Duplicate display names remain
distinct cards; picker selection and the active `*` marker use the path, not the name. The
choice is made before parsing, so it is the same choice every run makes.

A card whose stem is `me` — `Me.png`, `Me.json` or `Me.md`, any case — is read and then put
aside: it never reaches the **F3** list, because it describes you rather than being someone
to talk to. It is read at startup too, not only when the picker opens, and one such card is
enough for the run whether or not the picker is ever opened.

In short, special files are rejected and reads are byte-capped: card files are limited to 16 MiB and
session files to 32 MiB. Symlinks to regular files still work, while FIFOs, sockets,
devices, and directories are rejected before opening; the capped read does not trust a
file's reported length. A card is a TavernCard — a `.json` file, or a `.png` carrying the
same JSON — or a `.md` file whose entire Markdown body is the personality. A Markdown card takes its name from
the file name without the extension and carries no scenario, so the picker commits it as
it stands, and its Markdown reaches the model as written. It has no post-history field
either, so the only lever for an instruction of that kind is the closing paragraph of its
body.

From a TavernCard the app reads `name`, `description`, `personality`, `scenario`,
`system_prompt`, `post_history_instructions`, `first_mes`, `alternate_greetings`, and
the picture. The card's instructions come from `system_prompt`, or from the older
`system_notes` spelling when a card carries that instead, and from nothing when it
carries neither; `post_history_instructions` is the card's closing ask, sent as the last
line of the one leading system message, beside — never inside — the recap-able
conversation, so it stays the last thing the model reads before the transcript and a
recap can never drop it. The fields the standard defines and this app deliberately never
reads — `mes_example`, `character_book`, `creator_notes`, `tags`, `creator`, and
`character_version` — carry no weight here, so a card whose voice leans on its example
dialogue or its lorebook loses that part of it; the field-by-field standard is in
[docs/CARDS.md](CARDS.md). The card's text reaches the model with its name macros expanded:
`{{char}}` becomes the character's name — the card's `name`, or a `.md` file's stem — and
`{{user}}` becomes your name as `App::user_name` settles it: the Me card's `name` while one
names you, and `DP_USER_NAME` otherwise — whatever the macro's case; any other `{{...}}` is
left as written.

A Me card is held to the same standard and read the same way, and it is read for less:
its `name` is what `App::user_name` answers with and what `{{user}}` expands to, its
`description` — for a `Me.md`, its whole body — is what the model is told about you, and its
picture is the one drawn in the history's lower-left corner. The rest of the fields are
deliberately not read from one: `personality`, `scenario`, `system_prompt`,
`post_history_instructions`, `first_mes` and `alternate_greetings` all describe a character
playing a part, and a card about you is not playing one. The description travels in the same
single leading system message every request carries, as its own block between the persona's
prompt and the reply-language note, under a heading in the interface's language — `About the
user`, or `Sobre el usuario`. A Me card with a blank description adds neither heading nor
block, so the request is byte for byte what it was without the card, and its name still
names you.

The prompt is composed when the backend is rebuilt, so a changed user name reaches the next
request's prompt, while an opening already in the history stays as it was said under the name
then in force.

The picker walks the card's own choices before it commits. The cards come first; a card
with nothing to choose commits at once, which is what a `.md` persona always does. A card
that offers scenarios steps to its scenario list — `(none)`, then every scenario the card
offers — and the row chosen there is the scenario the character answers in, or none at
all. A card that offers two or more openings then steps to its opening list: one row per
opening, the card's own `first_mes` first when it writes one, then its
`alternate_greetings`, with no way-out row, since **Left** already leaves the step. The
opening chosen starts the fresh conversation as the character's first turn, above your
first line, and the scenario chosen a step earlier still rides in the persona prompt: the
two answers both stand, because they answer two different questions. A card with several
openings always opens with one of them; a card with exactly one uses it without asking.
`(none)` on the scenario list puts no scenario in play. **Left** goes back one step — from
the openings to the scenarios when that list was shown, and from the scenarios to the
cards — and **Esc** cancels, as it does on the cards.

The character you pick becomes the persona the agent answers as. Its prompt — its name,
description and personality, its instructions and the scenario in play — rides in every
request as the leading system message, beside — never inside — the conversation a recap
compacts, so compaction can never drop it. Its name labels new agent turns. Each committed turn stores the actor label from its commit
time, so a later rename, character change, or interface-language change does not rewrite the
apparent authorship of an earlier turn; the wire role and message content are unchanged. The notice a choice leaves names the character,
and names the scenario when one is in play; the composed prompt itself is never printed.

Choosing a different character, or `(none)`, opens a fresh conversation: what the previous
character said is cleared along with any reply still being generated or queued, and any
recap built from the erased turns is dropped with them.

A card can carry a picture as well as a persona. A `.png` card's own pixels are its picture,
a `.json` card takes one from a base64-encoded picture under `extensions.art` — the standard's
own place for it — or under the older top-level `art`, and a `.md` persona carries none. The
picture is drawn into the history as a watermark in the lower-right corner of the text
column, behind the words and never over them, keeping its own proportions and re-fitting
whenever the window changes size. A Me card's picture is drawn the same way in the same
column's lower-left corner, facing the character's: each is a watermark, so it only paints
cells the words left blank, and where the two reach the same cell the character's glyph is
already there — it is painted first, and the user's picture gives up that cell rather than
the other way round. Neither one is drawn at all when the room it was given cannot hold even
a single cell of it, which is what leaves the whole column to the character in a small
window. By default it is braille dots — square dots two to a
column and four to a row of the cell, so the art is sampled at eight times the resolution
of the old one-glyph-per-cell rendering, with the dots dithered against a fixed pattern so
a single dim foreground can show shading and a soft edge. `blocks` on the F2 screen brings
back the block-glyph watermark this app drew before, and `off` draws no picture. Art that
will not decode, or that is past the size the app is willing to sample, is simply no
picture — the card loads and plays exactly as it otherwise would.

## The F4 persona screen

The persona screen is a read of the character the last **F3** choice committed: the app keeps
that card beside its picture, so the screen needs no scan of its own. It is offered only while
a character is in play — while the agent plays itself there is nothing to show, and **F4** is
neither hinted nor armed. It shows the character as labelled sections, one per line-group, in
one fixed order — `Character` with the card's name, then `Description`, `Personality`, the
`Scenario` in play when the card has one, which the picker always asks for, every
`Scenarios` the card offers with `*` against the one in play, the card's `Notes` — the
card's instructions, so its `system_prompt` where it carries one — then `After the
conversation`, the card's closing ask, which is its `post_history_instructions`, and the
`File` it was read from. A card field holding nothing prints no section, so a sparse card
is a short screen and a `.md` persona, whose whole body is its description, reads as one
paragraph.

It is as wide as the scenario list — 90% of the screen — and centered, and it grows to its
content but never past the screen. A card taller than the screen scrolls: **Up**/**Down** move
one display line, **PageUp**/**PageDown** half a screen, **Home** jumps to the first line, and
there is deliberately no jump to the last; a shorter card simply ends. Typing, **Enter**, **F2**
and **F3** are inert while it is open, and it commits nothing: it changes neither the character
nor the scenario nor the conversation, and closes on **Esc** or a second **F4** without leaving
a notice.

## The request

Requests `POST` to `{DP_BASE_URL}/chat/completions` with the conversation history — user
and agent turns plus the current recap. System notices are UI status text and are never
sent. Works with Ollama `/v1`, a llama.cpp server, OpenRouter, and OpenAI.

SSE decoding retains delta and usage items together, joins multiline `data:` fields, tolerates
null/empty content and unknown JSON fields, honors explicit `[DONE]`, and finishes normally at
EOF without `[DONE]`. HTTP bodies and SSE events are byte-capped: complete response bodies,
including the `/models` probe and error bodies, at 16 MiB, partial SSE lines at 1 MiB, and
accumulated SSE events at 4 MiB. Oversize input becomes a visible response error.
`length` and `content_filter` finish reasons produce localized visible notices; other
finish reasons are accepted for now. A successful or streamed reply whose
content is only whitespace is treated as an empty reply, while valid internal whitespace is
preserved.

A reply's structured data rides along as data, never as execution. Beyond plain text, a
message can carry typed parts: reasoning text, typed content parts, and tool calls with
their id, name, and arguments. Both streaming and non-streaming replies decode content as
either a string or an array, along with reasoning fields and `tool_calls`, and unknown JSON
object fields are ignored everywhere on decode. These parts are app-local — displayed and
kept in the session file — while a turn still serializes as plain text on the wire, so the
request format stays compatible and a tool call is never sent back without a tool result.
No tool is ever executed and no tool result is synthesized: a tool-call reply is displayed
with its data and a localized "not executed" notice, and `finish_reason` `tool_calls` is
accepted. A malformed whole response fails through the existing visible error path, while an
unsupported or malformed individual part keeps the reply's valid text and adds one localized
notice naming the problem.

The interface language travels to the model too: a run answering in Mexican Spanish adds a
line to its leading system message — written in English, where the rest of the prompt is
composed — telling the model to answer in Spanish however the user writes. English (US)
sends no such line; it is the endpoint's own default, and an instruction that asks for
nothing still costs a prompt's worth of tokens. The card's post-history instructions, when
the card wrote them, are the last line of that same message, after the persona and after
the reply-language line where the interface sends one, so they close it and the model
reads them just before the conversation. The recap request's own instructions stay
English in either language: they are the app's internal machinery, not its voice.

A streaming reply may run as long as it keeps sending data; a non-streaming request has a
five-minute total deadline. Some compatible servers reject the `stream_options` field
OpenAI invented, so a streaming request answered with HTTP 400 is retried once without it.
The recap request carries the other invented field, `reasoning_effort: "none"`, and is
retried without it on a 400 the same way: a thinking model spends the recap's own token cap
on reasoning and answers with no recap at all. A chat request never sends it — there the
thinking is part of how the reply is written, not overhead on the way to it.

## Token accounting

Accounting prefers the server's reported `usage` totals — streaming requests ask for them
with `stream_options.include_usage` — and falls back to an estimate of four ASCII
characters per token, counting every non-ASCII character as a whole token, when the
endpoint reports nothing.

The budget is priced from the last prompt the endpoint measured, plus the estimate of
whatever has been added since that measurement. The measured figure is the whole prompt as
the server counted it — the character card and the request framing included, neither of
which ever appears in the conversation, so no estimate of the conversation can see them —
which is why a session with a large card compacts earlier than counting its turns suggests.
A card carrying a large `system_prompt` is a large card by that measure, because those
instructions ride in front of every request: it takes proportionally more of
`DP_CONTEXT_LIMIT` and compacts earlier. A reported `prompt_tokens` of zero is not a
prompt, so it anchors nothing.

The anchor dies with the conversation it measured: a recap, choosing a character, and a
committed interface language each drop it, and pricing falls back to the estimate until the
next reply reports a prompt of its own. Endpoint-identity changes (`base_url`, `model`,
`api_key`, or `stream`) clear the window, anchor, recap failures, and session metrics and
advance the backend epoch. Prompt-only changes clear the anchor while retaining the endpoint
window and session measurements; transport-only timeout/retry changes advance the epoch
while preserving the anchor, window, and measurements; a token-limit change keeps the anchor,
window, and measurements and reopens recap attempts. Portrait, session, and export-path-only
changes are local: they neither rebuild nor advance the epoch. A late reply from an older
epoch may settle its own visible turn, but stale usage, window, metrics, and recap/compaction
updates cannot mutate the new backend generation.

The endpoint is also asked what window it serves, from its `/models` listing. Where the
listing reports one, the smaller of that and
`DP_CONTEXT_LIMIT` is the budget in force: the readout, the 80% threshold, the recap's own
cap and the over-budget notice all work to it, because a limit left above what the server
will serve only guarantees a refused request. Where it reports none — Ollama's and LM
Studio's OpenAI-compatible listings publish no window — the configured limit stays the only
ceiling, and nothing is inferred from the silence. A context left unlimited stays unlimited:
the measured window never turns an unlimited conversation into a bounded one. The question is
asked once per backend, at startup and again after any committed settings change, under a
five-second deadline, and it is not asked at all when no budget is set.

The input block's title shows that price: `4210/8000 tok` once the endpoint has measured
every turn on record, and `~4210/8000 tok` for as long as anything in it is still estimated
— no measurement yet, or turns added after the last one.

## Recaps

When the prompt the next request is expected to send reaches 80% of `DP_CONTEXT_LIMIT` —
or, before the first recap, when it only fits by keeping fewer turns than one exchange — the
agent summarizes the older
turns and they are replaced by that summary. The turns kept verbatim are the last ones that
fit the budget, at most one exchange: the reply the newest message is answering, and that
message itself. Those two stay as written because a summary carries a scene's facts but not
its prose, and a paraphrased question is no longer the question being answered.

The recap is asked for as a fixed set of sections — the scene or the objective, the cast
or the files, what is established, what stands where it does, which threads are still
open, and the voice the conversation is written in — so a story in play and a coding
session keep the same kind of record, and so the recap itself carries on in the language
the conversation is in rather than the one the request was written in. It recaps only what
the conversation established: the character in play, its card and the standing instructions
the agent answers under ride every request already, so the recap is asked to leave them out
rather than keep a second copy that can drift. The ask goes
*after* the turns it recaps, not before them: ahead of a long transcript a model reads the
ask as part of the conversation and answers it instead of summarizing it. When a recap is
already on record it is handed over with the older turns, and the ask then says to fold
the two into one: carry forward whatever the newer turns never mention, let the newer
turns win where the two disagree, and accept that whatever is left out is lost.

In short, tiny budgets disable recap safely when `limit < summary_reserve(limit) + 4` (the
reserve plus even one kept turn's allowance cannot fit): proactive
and forced recap planning are skipped, and an over-budget request uses the request-only trim
or the visible trim-failed error. Zero endpoint-reported window fields fall through
individually; zero is unknown and is never stored, while an explicit unlimited zero stays
unlimited. The recap request is capped at `summary_reserve` — an eighth of `DP_CONTEXT_LIMIT`, held
between 1024 and 2048 tokens — so a summary cannot refill the budget it was meant to free,
while the sections it is asked for still fit; the floor is there because a thinking model
can spend a smaller cap entirely on reasoning and answer with no recap at all. The same
figure is what the kept tail is budgeted against. Deciding *where* the tail is cut stays
estimated even once a prompt has been measured: a reported total describes one whole request,
while the cut needs the cost of each turn, and the next request's own measurement prices the
recap that came out of it. A recap that comes back empty is refused, and so is one whose
completion spent the whole cap it was given: a reply that ends on the cap stopped
mid-section, and half a memory filed as the whole one loses everything after the cut for
good. Either way the turns it was meant to replace are left standing and the failure is
reported instead. In particular, a truncated finish reason is rejected even when usage is absent, including a `Length` finish without a usage object. A history whose whole
content already fits inside that kept tail has nothing older to recapitulate, so it is
left as is. Once a recap exists, only the 80% threshold triggers another one.

A recap request is itself a request, so it has to fit inside the window too. When the
endpoint reported one and the transcript handed to the summarizer is larger than what the
window leaves over for the recap's own answer and its ask, the largest turn still above its
fair share loses its middle — the opening and the closing kept, with a marker saying how many
tokens went missing — largest first, until the total fits. Only the copy the summarizer reads
is shrunk: the history on record and every chat request keep each turn exactly as written, and
a transcript that already fits is not touched at all. This exists for the shape the failure
actually has, where one pasted file or terminal dump carries the session's tokens; the
conversation around it survives untouched.

When a lone oversized chat turn has no older turn to recap — the kept tail is the whole
history, or forced recovery has `split == 0` — the chat request gets a **request-only**
bounded middle trim instead. The largest turn loses its middle in the cloned request copy,
with opening and closing kept, a marker counting omitted tokens, and a localized visible
notice saying that stored history is unchanged. If even that copy cannot fit, the existing
visible error path is used with a localized error; stored messages are never rewritten
and no second recap is attempted after a trim.

A failed recap is counted. Three in a row call further attempts off, and the notice says so
once — the failures counted, what the conversation costs, the ceiling it is over, and the two
settings that can change the outcome: the token limit and the model behind it. A summarizer
that cannot summarize cannot be asked again on every send, which is how one broken recap turns
into a chat that never answers; with the attempts called off, requests go out over budget, the
only way such a session keeps answering at all. Committing an endpoint-identity change,
changing the token limit, or opening a fresh conversation reopens the attempts. Transport-
only, prompt-only, and local-only commits retain the blocked state; only those remedies the
notice names change it.

A context refusal can trigger at most one forced recap, with a known context budget:
explicit context-length signatures on statuses other than `401`, `403`, and `429`; a `413`
at the estimated ceiling; or a `400`/`422` at that ceiling carrying structured context
evidence in parsed JSON `code`, `type`, or `param`. A status-only `400`/`422` is not
validated, and auth/rate-limit failures never recap even when their body contains a context
phrase. The forced recap keeps everything but the newest turn, and its `Compacted` result is
committed only after a successful non-empty retry. On failure the original history remains;
a retry that streamed text then failed keeps that text and follows the existing visible error
path with no second recap.

## When a reply fails

A reply that fails mid-stream keeps the text that already arrived, followed by the error.
A reply that fails having produced no text at all is recorded as a system notice rather
than a blank agent turn, and when nothing else is in flight or queued and the input line
is empty, the message is taken back out of the history and put verbatim into the input
line, so it can be sent again later — the server may simply have been down. An endpoint
that answers successfully with nothing at all is one of these failures, not an empty turn:
the request ended cleanly but produced nothing worth keeping, so the same hand-back
applies. The notice then reads `agent error: <the error> · message back in the input line,
Enter to try again`. When that hand-back is not possible — the input line already holds
other text, other sends are still in flight or queued, or the turn is no longer in the
history — the message stays where it is and the notice ends with `· message kept in the
history` instead. A reply stopped with **Ctrl-X** is not a failure: the text already on
screen is kept and nothing returns to the input line. Requests are serialized through a
queue of sends, so one reply is in flight at a time, a message sent meanwhile is not
part of the request ahead of it, and answers cannot land out of order while a recap runs. A request the endpoint refuses because the conversation no
longer fits its window is retried once behind a forced recap, as Recaps describes; when that
second request is refused too, the failure is reported like any other, with the message back
in the input line.
