# Throughput, cache and token readouts

The footer's lower right shows e.g. `23.4 tok/s · avg 19.8 tok/s · cache 25% · tok 2060`.
This is what each figure measures and when it is withheld. The measurement itself lives in
`src/app.rs`; the footer that prints it is in `src/ui.rs`.

## The live rate

The first figure is the reply now streaming: tokens per second over the window that
starts at its **first delta**, so queue and prompt-eval latency are excluded. Tokens are
estimated while it streams at four ASCII characters per token and one token per non-ASCII
character, and taken from the server's `completion_tokens` once the reply settles; when the
endpoint reports no `usage`, the settled figure falls back to that same estimate.

The rate is withheld for the first half second of a reply — below that the estimate swings
too widely to read — so the most recently settled reply's rate stands in meanwhile, as it
does whenever nothing is in flight.

A reply whose deltas arrive in one burst (a non-streaming reply, `DP_STREAM=0`) has no
streamed window to measure, so it is timed from the moment the request was sent, queue and
prompt-eval included; when even that span is negligible, no rate is recorded.

## `avg`

That same measurement folded over every settled reply in the current backend generation:
total settled completion tokens (the server's `completion_tokens` when reported, the estimate
otherwise) over total measured time, not the mean of the per-reply rates.

All readouts are epoch-scoped. An endpoint-identity rebuild clears the context window,
prompt anchor, recap failures, and session measurements. A prompt-only name/profile rebuild
clears the anchor but retains the endpoint window and session measurements. A timeout/retry
transport rebuild advances the epoch while retaining the anchor, window, and measurements; a
token-limit change retains the measurements and reopens recap attempts; a portrait or
session/export-path change does neither rebuild nor advance the epoch. A late reply from an
older epoch may settle its visible turn, but its usage, cache detail, token total, throughput,
window, and recap cannot update the new generation.

## `cache`

The prompt-cache hit *rate* as a whole-number percentage: the cached prompt tokens in
`prompt_tokens_details.cached_tokens` of the last usage the app recorded, as a share of that
usage's prompt tokens. A recap clears the token anchor but not that recorded usage, so the
cache figure survives it. Endpoints that report no cache detail, or a zero prompt-token
count, show `cache N/A`.

## Token counter

The last figure is the total the endpoint reported for the most recent reply — the
`total_tokens` of its `usage` object, prompt and completion together, never an estimate.
It is `tok N/A` while no reply has reported usage (the echo placeholder always, and any
server that omits `usage`), and also when the endpoint reports an all-zero total, which is
not a measurement.

The figure describes that one request, so it is not a running session sum and it is not
the size of the conversation. A recap that reshapes the history leaves it standing; it
changes only when the next reply reports a total of its own. The conversation's own size is
the readout in the input block's title, shown when `DP_CONTEXT_LIMIT` is set
([docs/CONFIGURATION.md](CONFIGURATION.md)), counted against that limit or the model's
reported context window, whichever is smaller. That readout leads with the `prompt_tokens` of
the last request the endpoint measured, not its `total_tokens`, which counts a completion
that is not part of the next prompt, plus an estimate of whatever was added afterwards. The
title prints the figure as `4210/8000 tok`, and prefixes the whole of it with `~` (as in
`~4210/8000 tok`) whenever any part is estimated, including when no request has been
measured yet.

## What `N/A` means

`N/A` means nothing has been measured yet, or the endpoint reports nothing at all. Failed
replies, canceled replies, and replies that never emitted a delta stay out of both
throughput figures. Switching character, picking `(none)`, or committing an interface
language that opens a fresh conversation clears the conversation, and every figure measured
from it goes with it: the live rate, the session average, the cache percentage and the
token total all start over.

## When the row is too narrow

The last row carries the `<F1> help` hint at the lower left. A row too narrow for the hint
and the figures together drops the hint; the readouts never move.

A row still too narrow for the figures without any hint drops whole figures from the left:
the live rate goes first, then `avg`, then `cache`. The token total is the one figure that
is never dropped, because the row is right-aligned and it is the last thing a shrinking
row should lose; when even it cannot fit, below the width of `tok N/A`, the row shows
nothing. What is left standing is always a complete figure — a narrow row never
shows half of one.
