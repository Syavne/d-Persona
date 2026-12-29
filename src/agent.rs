//! Chat backends: an OpenAI-compatible HTTP client and an offline echo placeholder.
//!
//! The [`Agent`] trait streams the assistant's reply as a sequence of text deltas,
//! so a real endpoint can render tokens as they arrive. The OpenAI backend decodes
//! the `text/event-stream` body through [`SseDecoder`], a pure, HTTP-free seam.

use std::collections::VecDeque;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use futures::StreamExt;
use futures::future;
use futures::stream::{self, BoxStream};
use reqwest::header::{CONTENT_TYPE, HeaderValue};
use serde::{Deserialize, Serialize};

use crate::app::{Message, Part, Role, estimate_text_tokens, estimate_tokens};
use crate::config::{Config, RetryPolicy};
use crate::lang::{self, Texts};

/// What one recap request produced: the recap text and reported usage, or the
/// failure, together with the bounded-retry outcomes it announced so the reply task
/// can surface them even when the recap itself failed.
pub struct SummaryOutcome {
    pub result: Result<(String, Option<Usage>), AgentError>,
    pub retries: Vec<RetryOutcome>,
}

/// Pinned, boxed recap future: the recap result and any retry outcomes it produced.
pub(crate) type SummaryFuture<'a> = Pin<Box<dyn Future<Output = SummaryOutcome> + Send + 'a>>;

/// A chat backend. Object-safe: `send` returns a pinned, boxed stream and
/// `summarize` a pinned, boxed future, so callers can hold an `Arc<dyn Agent>`
/// and drive both on the runtime.
///
/// Each `Ok` item is a reply delta or the token usage the server reported for the
/// request, in display order. The first `Err` item (or the end of the stream)
/// terminates that reply.
pub trait Agent: Send + Sync {
    /// Send the full conversation history and stream the assistant's reply.
    fn send(&self, history: Vec<Message>) -> BoxStream<'_, Result<AgentChunk, AgentError>>;

    /// Compress `old` into one recap that stands in for them in later histories,
    /// alongside the usage the summarizing request reported (when it reported any).
    /// `max_tokens` caps the recap the endpoint may produce, so a summary request
    /// cannot refill the budget it was meant to free. `window` is the endpoint's context
    /// window when it is known: a transcript too long for it is boxed turn by turn,
    /// because a recap request the endpoint refuses frees nothing.
    fn summarize(
        &self,
        old: Vec<Message>,
        max_tokens: usize,
        window: Option<usize>,
    ) -> SummaryFuture<'_>;
}

/// Failure surfaced to the chat as a System message; it never crashes the app.
#[derive(Debug, thiserror::Error)]
pub enum AgentError {
    #[error("request failed: {0}")]
    Request(#[from] reqwest::Error),
    #[error("agent returned HTTP {status}: {body}")]
    Http { status: u16, body: String },
    #[error("invalid agent response: {0}")]
    Response(String),
    #[error("summarize failed: {0}")]
    Summarize(#[source] Box<AgentError>),
    #[error("summarizer returned no recap")]
    EmptySummary,
    /// Not a transport failure: the endpoint answered and produced nothing. Treated as a
    /// failure because an empty turn is worth nothing to the conversation.
    #[error("empty reply")]
    EmptyReply,
    #[error("reply task failed: {0}")]
    Task(String),
}

/// The words servers use to say a prompt did not fit their window, each quoted from the
/// body they actually answer with: llama.cpp's typed `exceed_context_size_error` and its
/// "exceeds the available context size" (older builds answer "Context size has been
/// exceeded"), Ollama's "the prompt is longer than the context length", vLLM's and hosted
/// OpenAI's "maximum context length" beside the `context_length_exceeded` code, LM Studio's
/// "is greater than the context length", and the plain "prompt too long" a proxy answers
/// with. None of it is guessed: a server that says something else is not recognized here,
/// and the caller's own figure for what the conversation costs is what covers that case.
const OVER_LENGTH_SIGNATURES: [&str; 11] = [
    "exceed_context_size_error",
    "context_length_exceeded",
    "exceeds the available context size",
    "is larger than the max context size",
    "context size has been exceeded",
    "the prompt is longer than the context length",
    "exceeds maximum context length",
    "maximum context length",
    "is greater than the context length",
    "exceeds the context window",
    "prompt too long",
];

impl AgentError {
    /// The HTTP status a failed request carried, `None` for any other failure.
    #[must_use]
    pub fn http_status(&self) -> Option<u16> {
        match self {
            Self::Http { status, .. } => Some(*status),
            _ => None,
        }
    }

    /// Whether the failure is the endpoint refusing a prompt too long for its context
    /// window. Every compatible server answers this with a 400 or a 500 and its own prose,
    /// so the words are the signal — none of them reports `usage` on a request it refused.
    #[must_use]
    pub fn is_over_length(&self) -> bool {
        let Self::Http { body, .. } = self else {
            return false;
        };
        let body = body.to_lowercase();
        OVER_LENGTH_SIGNATURES
            .iter()
            .any(|signature| body.contains(signature))
    }

    /// Whether a JSON error carries structured context evidence rather than merely
    /// an HTTP client-error status. Providers put the useful signal in different
    /// places (`code`, `type`, or `param`), so all three are inspected. The message
    /// body is deliberately not needed here: `is_over_length` handles its explicit
    /// signatures, while this method recognizes a typed refusal even when the prose
    /// is provider-specific.
    #[must_use]
    pub(crate) fn has_structured_context_evidence(&self) -> bool {
        let Self::Http { body, .. } = self else {
            return false;
        };
        let Ok(value) = serde_json::from_str::<serde_json::Value>(body) else {
            return false;
        };
        let error = value.get("error").unwrap_or(&value);
        ["code", "type", "param"]
            .iter()
            .filter_map(|key| error.get(*key))
            .filter_map(|value| value.as_str())
            .any(|field| {
                let field = field.to_lowercase().replace('-', "_");
                OVER_LENGTH_SIGNATURES
                    .iter()
                    .any(|signature| field.contains(signature))
                    || field.contains("prompt_too_long")
                    || (field.contains("context")
                        && ["length", "window", "size", "exceed", "too_long"]
                            .iter()
                            .any(|word| field.contains(word)))
            })
    }
}

/// `prompt_tokens_details.cached_tokens`: prompt tokens the provider served from
/// its prefix cache instead of recomputing them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
pub struct PromptCache {
    #[serde(default)]
    pub cached_tokens: usize,
}

/// Token totals the server reported for one request.
///
/// Each field defaults to zero so a partial `usage` object — some compatible
/// servers report only a subset — still deserializes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
pub struct Usage {
    #[serde(default)]
    pub prompt_tokens: usize,
    #[serde(default)]
    pub completion_tokens: usize,
    #[serde(default)]
    pub total_tokens: usize,
    /// Prompt tokens served from the provider's prefix cache; `None` when the
    /// server reports no cache detail.
    #[serde(default)]
    pub prompt_tokens_details: Option<PromptCache>,
}

/// Why the endpoint ended a completion. Unknown reasons are retained rather than
/// rejected; the interface only gives special visible notices to the two truncation
/// reasons it knows how to explain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
    ContentFilter,
    Other(String),
}

/// One item from a streamed reply: reply text, reasoning text, a tool-call
/// fragment, a part problem, server token accounting, or the completion's finish
/// reason.
#[derive(Debug, Clone)]
pub enum AgentChunk {
    Delta(String),
    /// Reasoning text the endpoint exposed beside its answer; the reply task
    /// accumulates it into one [`Part::Reasoning`].
    Reasoning(String),
    /// One fragment of a streamed tool call. `index` ties the fragments of the
    /// same call together; `id` and `name` usually arrive on the first fragment
    /// and `arguments` accumulates across them. A non-streaming reply emits one
    /// complete fragment per call.
    ToolCall {
        index: usize,
        id: Option<String>,
        name: Option<String>,
        arguments: String,
    },
    /// An unsupported or malformed part of the reply, described for the one
    /// localized notice the reply task raises per reply.
    PartProblem(String),
    /// A bounded retry was scheduled or skipped for this request, decided from the
    /// status and headers before any body text; the reply task turns it into the one
    /// localized notice.
    Retry(RetryOutcome),
    Usage(Usage),
    Finish(FinishReason),
}

/// The largest `Retry-After` delay the bounded policy will sleep on: 30 seconds. A
/// policy-eligible response whose delay is above this is skipped, never waited out.
pub const MAX_RETRY_AFTER_MS: u64 = 30_000;

/// The outcome of one bounded-retry decision, made from the status and the
/// `Retry-After` header before any response body text is consumed or emitted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RetryOutcome {
    /// The response is not policy-eligible, or the policy is off: it fails like any
    /// other error and nothing is announced.
    NoRetry,
    /// The response is policy-eligible with a usable delay: sleep no longer than
    /// `delay` and retry the request once.
    Retry { delay: Duration },
    /// The response is policy-eligible but its delay is missing, an HTTP date,
    /// invalid, negative, or over the cap: skip the retry and announce the reason.
    Skip { reason: RetrySkip },
}

/// Why a policy-eligible retry was skipped instead of taken.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RetrySkip {
    /// The `Retry-After` delay is above the 30-second cap.
    DelayTooLong,
    /// The `Retry-After` is an HTTP date, which the bounded policy does not parse.
    HttpDate,
    /// No `Retry-After` header arrived.
    Missing,
    /// The `Retry-After` is not a number.
    Invalid,
    /// The `Retry-After` is a negative number.
    Negative,
}

/// Decide whether a failed attempt may be retried under the bounded policy. Only a
/// 429 or 503 carrying a numeric delta-seconds `Retry-After` of at most 30 seconds is
/// retried, and only once; every other policy-eligible response is skipped with a
/// reason, and an off policy or an ineligible status never retries.
#[must_use]
pub fn retry_outcome(status: u16, retry_after: Option<&str>, policy: RetryPolicy) -> RetryOutcome {
    if policy != RetryPolicy::Bounded || (status != 429 && status != 503) {
        return RetryOutcome::NoRetry;
    }
    let Some(header) = retry_after else {
        return RetryOutcome::Skip {
            reason: RetrySkip::Missing,
        };
    };
    let trimmed = header.trim();
    if let Ok(seconds) = trimmed.parse::<i64>() {
        if seconds < 0 {
            return RetryOutcome::Skip {
                reason: RetrySkip::Negative,
            };
        }
        let millis = u64::try_from(seconds)
            .unwrap_or(u64::MAX)
            .saturating_mul(1000);
        if millis > MAX_RETRY_AFTER_MS {
            return RetryOutcome::Skip {
                reason: RetrySkip::DelayTooLong,
            };
        }
        return RetryOutcome::Retry {
            delay: Duration::from_millis(millis),
        };
    }
    // Not a plain integer. All three HTTP-date forms carry a time separator and
    // alphabetic month/day/GMT tokens, so that is what names the skip; anything else
    // that is not a number is simply invalid. The date is never parsed into a delay.
    if trimmed.contains(':') && trimmed.bytes().any(|b| b.is_ascii_alphabetic()) {
        RetryOutcome::Skip {
            reason: RetrySkip::HttpDate,
        }
    } else {
        RetryOutcome::Skip {
            reason: RetrySkip::Invalid,
        }
    }
}

/// The localized reason a policy-eligible retry was skipped, for the one notice
/// that names it.
#[must_use]
pub fn retry_skip_reason(reason: RetrySkip, texts: &Texts) -> &'static str {
    match reason {
        RetrySkip::DelayTooLong => texts.retry_skip_delay_too_long,
        RetrySkip::HttpDate => texts.retry_skip_http_date,
        RetrySkip::Missing => texts.retry_skip_missing,
        RetrySkip::Invalid => texts.retry_skip_invalid,
        RetrySkip::Negative => texts.retry_skip_negative,
    }
}

/// The localized notice a retry outcome raises, or `None` when there is nothing to
/// report: a scheduled retry names the delay it will sleep, and a skip names the
/// reason the retry was not taken.
#[must_use]
pub fn retry_notice(outcome: &RetryOutcome, texts: &Texts) -> Option<String> {
    match outcome {
        RetryOutcome::NoRetry => None,
        RetryOutcome::Retry { delay } => Some(lang::fill(
            texts.notice_retry_scheduled,
            &[&delay.as_millis()],
        )),
        RetryOutcome::Skip { reason } => Some(lang::fill(
            texts.notice_retry_skipped,
            &[&retry_skip_reason(*reason, texts)],
        )),
    }
}

/// What every recap is asked for, in fixed sections. The recap stands in for the turns
/// it replaces in every later request, so the sections name what a later turn would
/// otherwise lose — and they cover a story in play and a coding session with the same
/// shape, which is why they are cast/files and scene/objective rather than one or the
/// other. English in either interface language: this is the app's machinery, not its
/// voice, and it never reaches the screen.
const RECAP_INSTRUCTION: &str = concat!(
    "You are writing the recap that replaces the conversation above. A later turn of\n",
    "this chat will know nothing about those turns but this recap, so write what that\n",
    "turn needs in order to carry on without repeating, re-asking, or contradicting\n",
    "what has already happened - and nothing else.\n",
    "\n",
    "Recap only what the conversation established, not what the agent was told. The\n",
    "character the agent plays, that character's card, and the standing instructions it\n",
    "answers under arrive again with the next turn: restating them spends the room this\n",
    "recap has and leaves two copies that can drift apart. So name the participants the\n",
    "conversation introduced and what each now knows, wants or owes, never what the\n",
    "card already says.\n",
    "\n",
    "Output exactly these sections, in this order, and omit one only when it truly has\n",
    "nothing to say:\n",
    "\n",
    "## Scene or Objective\n",
    "- one or two lines: what this conversation is, a story in play or the task being\n",
    "  worked on, and where it stands now.\n",
    "## Cast or Files\n",
    "- in a story: every participant, who they are, and how they relate to each other.\n",
    "- in code: every file, symbol, or command that matters, and why each matters.\n",
    "## Established Facts\n",
    "- what is true now: setting and backstory, decisions and their reasons, the limits\n",
    "  the user set, and exact values, numbers, dates and names.\n",
    "## State\n",
    "- what has already happened or been done, what is still in flight, what is stuck.\n",
    "## Open Threads\n",
    "- questions asked but not answered, promises made to the user, hooks set up and not\n",
    "  paid off, work still owed.\n",
    "## Voice\n",
    "- the language, person, tense and tone the conversation is written in. Write the\n",
    "  recap itself in that same language.\n",
    "\n",
    "Rules:\n",
    "- Terse bullets, not paragraphs.\n",
    "- Keep names, invented terms, file paths, quoted lines, numbers and identifiers\n",
    "  exactly as they appear.\n",
    "- Never state a fact the conversation does not establish; leave the unknown out.\n",
    "- Do not mention this recap, do not continue the conversation, do not answer it.",
);

/// Prepended when the oldest turn handed over already is a recap: compaction folds its
/// own previous recap in with the older turns, and without this the model is invited to
/// summarize the new turns alone and drop whatever only the old recap remembered.
const RECAP_MERGE_NOTE: &str = concat!(
    "The first message above is the recap of everything older than the rest of the\n",
    "conversation. Fold that recap and the newer turns into one recap: carry forward\n",
    "anything still true even when the newer turns never mention it, let the newer turns\n",
    "win wherever the two disagree, move finished work out of State as it completes, and\n",
    "drop only what is resolved. Whatever you leave out of the new recap is lost.",
);

/// The one system message for a recap request: the merge note ahead of the sections only
/// when a previous recap heads `old`, since that is when there are two records to fold.
#[must_use]
fn recap_instruction(old: &[Message]) -> String {
    match old.first() {
        Some(message) if message.role == Role::Summary => {
            format!("{RECAP_MERGE_NOTE}\n\n{RECAP_INSTRUCTION}")
        }
        _ => RECAP_INSTRUCTION.to_string(),
    }
}

/// How many tokens the omission marker costs, reserved out of a turn's allowance before
/// its ends are chosen, so the boxed body still fits the allowance it was given.
const MARKER_ROOM: usize = 16;

/// Smallest allowance a turn is ever boxed down to. A history long enough to make its
/// fair share tiny cannot be recapped usefully at all, and boxing every turn to a
/// handful of tokens would only produce a confident-sounding recap of nothing.
const MIN_BOX_ALLOWANCE: usize = 64;

/// What the middle of a boxed turn says in the transcript the summarizer reads. English
/// like [`RECAP_INSTRUCTION`]: the app's machinery, seen only by the endpoint, never the
/// screen. The count is the app's own estimate of what went missing, which is what makes
/// the omission visible to the model rather than silent.
#[must_use]
fn omitted_marker(omitted: usize) -> String {
    format!("\n[… {omitted} tokens omitted …]\n")
}

/// The byte offsets of the longest prefix and longest suffix of `text` that together
/// estimate under `room`; everything between them is what a boxed turn loses. Costs are
/// accumulated character by character, so a multibyte character is never split and a
/// non-ASCII run costs its own token rather than a quarter of one.
///
/// When `room` is too small for both ends the pair collapses to one point, which leaves
/// the marker alone: an empty transcript is the honest answer, not a mangled one.
#[must_use]
fn keep_ends(text: &str, room: usize) -> (usize, usize) {
    let half = room / 2;
    let cost = |ascii: usize, other: usize| ascii / 4 + other;

    let mut head = 0usize;
    let (mut ascii, mut other) = (0usize, 0usize);
    for (offset, c) in text.char_indices() {
        let (next_ascii, next_other) = if c.is_ascii() {
            (ascii + 1, other)
        } else {
            (ascii, other + 1)
        };
        if cost(next_ascii, next_other) > half {
            break;
        }
        (ascii, other) = (next_ascii, next_other);
        head = offset + c.len_utf8();
    }

    let mut tail = text.len();
    let (mut ascii, mut other) = (0usize, 0usize);
    for (offset, c) in text.char_indices().rev() {
        let (next_ascii, next_other) = if c.is_ascii() {
            (ascii + 1, other)
        } else {
            (ascii, other + 1)
        };
        if cost(next_ascii, next_other) > half {
            break;
        }
        (ascii, other) = (next_ascii, next_other);
        tail = offset;
    }

    if tail < head {
        (head, head)
    } else {
        (head, tail)
    }
}

/// One turn's body shrunk to `allowance` tokens: opening and closing kept, middle
/// replaced by [`omitted_marker`]. The room is cut until the estimate agrees, because the
/// marker itself costs tokens and the estimate counts four characters to a token — so the
/// allowance bound holds for every allowance of at least `MARKER_ROOM` tokens. Below
/// that, boxing stops at the marker alone and the result can exceed the allowance. Both
/// callers rely on the bound for a body already over its allowance: `box_oversize` boxes
/// with at least `MIN_BOX_ALLOWANCE` (64), while `trim_oversized_request` re-checks the
/// whole request and rejects the trim when it still exceeds its limit.
#[must_use]
fn box_body(body: &str, allowance: usize) -> String {
    box_body_with_omission(body, allowance).0
}

/// The request-only middle trim, including how many tokens the marker says were
/// omitted. The caller checks the resulting whole-request estimate before sending.
#[must_use]
pub(crate) fn box_body_with_omission(body: &str, allowance: usize) -> (String, usize) {
    let mut room = allowance.saturating_sub(MARKER_ROOM);
    loop {
        let (head, tail) = keep_ends(body, room);
        let dropped = estimate_text_tokens(&body[head..tail]);
        let mut boxed = String::with_capacity(body.len().min(head + (body.len() - tail) + 64));
        boxed.push_str(&body[..head]);
        boxed.push_str(&omitted_marker(dropped));
        boxed.push_str(&body[tail..]);
        if estimate_text_tokens(&boxed) <= allowance || room == 0 {
            return (boxed, dropped);
        }
        room = room.saturating_sub(room / 4 + 1);
    }
}

/// Shrink the turns handed to a summarizer so the recap request itself fits inside the
/// endpoint's window. While the whole transcript is over `room`, the largest turn still
/// above its fair share loses its middle, largest first, until the total fits or no turn
/// is over its share — which is the shape the failure actually has: one pasted file or
/// terminal dump carries the session's tokens, and boxing it keeps what it was and where
/// it started, while the conversation around it survives untouched.
///
/// This shrinks only the copy sent to the summarizer. The app's history and every chat
/// request keep each turn exactly as written, and a transcript that already fits is
/// returned untouched, so the ordinary case pays nothing.
#[must_use]
fn box_oversize(old: Vec<Message>, room: usize) -> Vec<Message> {
    let mut total = estimate_tokens(&old);
    if old.is_empty() || total <= room {
        return old;
    }
    let share = (room / old.len()).max(MIN_BOX_ALLOWANCE);
    let mut old = old;
    while total > room {
        let Some((index, size)) = old
            .iter()
            .enumerate()
            .map(|(index, message)| (index, estimate_text_tokens(&message.content)))
            .filter(|(_, size)| *size > share)
            .max_by_key(|(index, size)| (*size, std::cmp::Reverse(*index)))
        else {
            break;
        };
        let boxed = box_body(&old[index].content, share);
        total = total - size + estimate_text_tokens(&boxed);
        old[index].content = boxed;
    }
    old
}

/// Tokens the transcript of a recap request may occupy: the endpoint's `window`, minus
/// the room the recap's own answer takes and the room the instruction and merge note take
/// when they ride along. Saturating, because an endpoint whose window is smaller than the
/// recap's ask has no room for a transcript at all.
#[must_use]
pub fn recap_room(window: usize, max_tokens: usize) -> usize {
    let framing = estimate_text_tokens(RECAP_INSTRUCTION) + estimate_text_tokens(RECAP_MERGE_NOTE);
    window.saturating_sub(max_tokens + framing)
}

/// How long the window probe may take. `/models` answers as soon as the server is up, so a
/// short deadline costs nothing on a working endpoint and keeps an unreachable one from
/// delaying the first keystroke.
const PROBE_TIMEOUT: Duration = Duration::from_secs(5);

/// Maximum bytes accumulated from one complete HTTP response body.
pub const MAX_HTTP_BODY_BYTES: usize = 16 * 1024 * 1024;
/// Maximum bytes in one buffered SSE line, excluding its newline.
pub const MAX_SSE_LINE_BYTES: usize = 1024 * 1024;
/// Maximum bytes accumulated for one SSE event before it is decoded.
pub const MAX_SSE_EVENT_BYTES: usize = 4 * 1024 * 1024;

/// The older llama.cpp listing, which carried the window inside `meta`.
#[derive(Deserialize)]
struct ModelMeta {
    #[serde(default)]
    n_ctx: Option<usize>,
}

#[derive(Deserialize)]
struct ModelListing {
    data: Vec<ModelWindowEntry>,
}

/// One `/v1/models` entry. Each window field is named by a different compatible server:
/// `context_length` by llama.cpp, `max_model_len` by vLLM, `max_context_length` beside
/// `context_length` where a server separates its ceiling from what is loaded, and
/// `meta.n_ctx` by older llama.cpp builds. The id decides whether the entry describes the
/// model this run is asking for.
#[derive(Deserialize)]
struct ModelWindowEntry {
    #[serde(default)]
    id: String,
    #[serde(default)]
    context_length: Option<usize>,
    #[serde(default)]
    max_model_len: Option<usize>,
    #[serde(default)]
    max_context_length: Option<usize>,
    #[serde(default)]
    meta: Option<ModelMeta>,
}

/// The window a listing reports for one model: the loaded window ahead of the ceiling, so
/// a server that has a big window but has loaded a small one is not trusted with more than
/// it can serve today. `None` for an entry that names no window at all.
#[must_use]
fn reported_window(entry: &ModelWindowEntry) -> Option<usize> {
    entry
        .context_length
        .filter(|window| *window > 0)
        .or_else(|| entry.max_model_len.filter(|window| *window > 0))
        .or_else(|| entry.max_context_length.filter(|window| *window > 0))
        .or_else(|| {
            entry
                .meta
                .as_ref()
                .and_then(|meta| meta.n_ctx)
                .filter(|window| *window > 0)
        })
}

/// The window `body` reports for `model`: the entry whose id matches it, or the lone entry
/// of a single-model server whose id is a path rather than the name typed into the model
/// row. A listing of several models, none carrying that id, says nothing about the one in
/// use, and `None` is the honest answer.
///
/// # Errors
/// [`AgentError::Response`] when the body is not the JSON this reads.
fn listing_window(body: &str, model: &str) -> Result<Option<usize>, AgentError> {
    let listing: ModelListing = serde_json::from_str(body)
        .map_err(|error| AgentError::Response(format!("models listing: {error}")))?;
    let chosen = listing
        .data
        .iter()
        .find(|entry| entry.id == model)
        .or_else(|| listing.data.first().filter(|_| listing.data.len() == 1));
    Ok(chosen.and_then(reported_window))
}

/// Read a complete response body without ever growing the buffer past the fixed cap.
/// Reqwest's `text()`/`bytes()` collect first; streaming chunks here makes the ceiling
/// enforceable for successful listings, JSON completions, and error bodies alike.
async fn response_body(mut response: reqwest::Response) -> Result<String, AgentError> {
    let mut bytes = Vec::new();
    while let Some(chunk) = response.chunk().await? {
        if bytes.len().saturating_add(chunk.len()) > MAX_HTTP_BODY_BYTES {
            return Err(AgentError::Response(format!(
                "HTTP response body exceeds {MAX_HTTP_BODY_BYTES} bytes"
            )));
        }
        bytes.extend_from_slice(&chunk);
    }
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

/// Ask the endpoint what context window it serves for the model in use.
///
/// Only the servers that publish one answer: llama.cpp and vLLM do, while Ollama's and LM
/// Studio's OpenAI-compatible listings carry no window at all, and nothing is guessed from
/// their silence. A server that answers an error is answered the same way: `None`, because
/// a failed probe says no more than a listing without a window does.
///
/// # Errors
/// [`AgentError::Request`] when the request itself fails, [`AgentError::Response`] when the
/// body is not the JSON this reads.
pub async fn probe_context_window(config: &Config) -> Result<Option<usize>, AgentError> {
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_millis(config.connect_timeout_ms))
        .timeout(PROBE_TIMEOUT)
        .build()?;
    let url = format!("{}/models", normalized_base_url(&config.base_url));
    let mut request = client.get(&url);
    if !config.api_key.is_empty() {
        request = request.bearer_auth(&config.api_key);
    }
    let response = request.send().await?;
    if !response.status().is_success() {
        return Ok(None);
    }
    let body = response_body(response).await?;
    listing_window(&body, &config.model)
}

/// Build the backend `config` describes, carrying `persona` as its character prompt,
/// `post_history` as the card's closing instruction, and `self_profile` as what the
/// user's own `Me` card says about the user.
///
/// Returns the chosen agent plus an optional one-time note taken from `config`'s
/// language table: a blank base URL selects the [`EchoAgent`] placeholder, anything
/// else an [`OpenAiAgent`] built from the same settings. Rebuilding after a
/// configuration change therefore needs no extra reporting; the caller already told
/// the chat what is now in effect.
///
/// `persona` is the composed character prompt and `post_history` the card's
/// post-history text, each `None` when it carries nothing. The placeholder ignores
/// both: an echo reply has no character to play and nothing to instruct.
///
/// # Errors
/// Returns [`AgentError::Request`] if the HTTP client cannot be constructed.
pub fn build_agent(
    config: &Config,
    persona: Option<&str>,
    post_history: Option<&str>,
    self_profile: Option<&str>,
) -> Result<(Arc<dyn Agent>, Option<String>), AgentError> {
    if !config.endpoint_configured() {
        let texts = config.texts();
        return Ok((
            Arc::new(EchoAgent {
                recap: texts.placeholder_summary,
            }),
            Some(texts.placeholder_note.to_string()),
        ));
    }
    Ok((
        Arc::new(OpenAiAgent::new(
            config,
            persona,
            post_history,
            self_profile,
        )?),
        None,
    ))
}

/// OpenAI-compatible backend that POSTs to `{base_url}/chat/completions`.
pub struct OpenAiAgent {
    /// Client for streamed requests: a per-read timeout lets a long reply run on.
    stream_client: reqwest::Client,
    /// Client for one-shot requests (non-streaming chat and every recap): a total
    /// deadline instead of a per-read one, because the head carries the reply.
    plain_client: reqwest::Client,
    base_url: String,
    model: String,
    api_key: Option<String>,
    stream: bool,
    /// Character prompt prepended to every chat request as a system message; it
    /// lives only in the request, so no recap can replace it.
    persona: Option<String>,
    /// The card's post-history text, folded into that same leading system message after
    /// the persona and the note: the last thing the model reads before the transcript,
    /// where an instruction to keep replies short does the most work. `None` leaves the
    /// message exactly as a card without the field sends it.
    post_history: Option<String>,
    /// The reply-language note this language's table carries, appended to that
    /// system message; `None` leaves the endpoint to its own default.
    reply_language_note: Option<&'static str>,
    /// What the user's own `Me` card says about the user, already labelled with this
    /// language's heading ("About the user: …") and carried by every chat request beside
    /// the persona. `None` when no `Me` card was found or it described nothing, which
    /// leaves the system message byte-identical to one without the feature. It is
    /// labelled at build time because the heading comes from the language table, and the
    /// table is only ever read from a `Config`.
    self_profile: Option<String>,
    /// The bounded-retry policy this backend applies to 429/503 responses, read from
    /// the config at build time so a change rebuilds the transport and the policy.
    retry_policy: RetryPolicy,
}

/// How one request is put together.
#[derive(Debug, Clone, Copy)]
struct RequestOptions {
    /// Ask for an SSE body rather than one JSON completion.
    stream: bool,
    /// Send `stream_options.include_usage`; only meaningful while streaming.
    include_usage: bool,
    /// Send `reasoning_effort: "none"`, for a request whose answer should not be thought
    /// about — a recap, which is a re-reading task, not a reasoning one.
    no_reasoning: bool,
    /// Cap on generated tokens; `None` leaves the endpoint default in force.
    max_tokens: Option<usize>,
}

/// Trim whitespace and the trailing slashes a pasted URL tends to carry, so the
/// request path never becomes `//chat/completions`.
#[must_use]
fn normalized_base_url(raw: &str) -> String {
    raw.trim().trim_end_matches('/').to_string()
}

impl OpenAiAgent {
    /// Build the backend with separate clients for streamed and one-shot requests,
    /// plus a streaming toggle, the persona, the card's post-history text and the user's
    /// own profile carried by every chat request.
    ///
    /// # Errors
    /// Returns [`AgentError::Request`] if an HTTP client cannot be constructed.
    pub fn new(
        config: &Config,
        persona: Option<&str>,
        post_history: Option<&str>,
        self_profile: Option<&str>,
    ) -> Result<Self, AgentError> {
        let stream_client = reqwest::Client::builder()
            .connect_timeout(Duration::from_millis(config.connect_timeout_ms))
            .read_timeout(Duration::from_millis(config.read_timeout_ms))
            .build()?;
        let plain_client = reqwest::Client::builder()
            .connect_timeout(Duration::from_millis(config.connect_timeout_ms))
            .timeout(Duration::from_millis(config.plain_timeout_ms))
            .build()?;
        let texts = config.texts();
        // Labelled here, once per backend, so the composer stays a join of whole parts
        // and a blank profile can never become a heading standing on its own line.
        let self_profile = self_profile
            .map(str::trim)
            .filter(|profile| !profile.is_empty())
            .map(|profile| format!("{}: {}", texts.about_user_heading, profile));
        Ok(Self {
            stream_client,
            plain_client,
            base_url: normalized_base_url(&config.base_url),
            model: config.model.clone(),
            api_key: (!config.api_key.is_empty()).then(|| config.api_key.clone()),
            stream: config.stream,
            persona: persona.map(str::to_string),
            post_history: post_history.map(str::to_string),
            reply_language_note: texts.reply_language_note,
            self_profile,
            retry_policy: config.retry_policy,
        })
    }

    /// Compose the `messages` of a chat request: the leading system message when this
    /// run has one, then `history` mapped to wire roles.
    ///
    /// That system message carries up to four parts, each on its own line and any part
    /// that is absent left out: the persona, the user's own profile, the reply-language
    /// note, and the card's post-history text. The order is deliberate — the profile
    /// follows the character prompt so the model learns who it is talking to before it
    /// learns how to answer, and the post-history closes the message because it is the
    /// last instruction the model reads before the transcript, which is as close to the
    /// standard's intended position as a request with a single system message can put it.
    /// One system message is what every chat template honors.
    ///
    /// There is exactly one system message here and nothing follows the history. The
    /// persona, the profile and the post-history ride in the request only, never in the
    /// app's history, so a recap cannot compact them away.
    fn wire_messages(&self, history: Vec<Message>) -> Vec<WireMessage> {
        let mut parts: Vec<&str> = Vec::new();
        if let Some(persona) = self.persona.as_deref() {
            parts.push(persona);
        }
        // The profile is gated twice on purpose, as post-history is: the app already
        // turns a blank `Me` card into `None`, and trimming here keeps a stored blank
        // from leaving a bare heading on the message.
        if let Some(profile) = self.self_profile.as_deref() {
            let profile = profile.trim();
            if !profile.is_empty() {
                parts.push(profile);
            }
        }
        if let Some(note) = self.reply_language_note {
            parts.push(note);
        }
        // A stored blank is treated as absent here as well as at the app's gate, so a
        // whitespace-only card never leaves an empty line on the end of the message.
        if let Some(post_history) = self.post_history.as_deref() {
            let post_history = post_history.trim();
            if !post_history.is_empty() {
                parts.push(post_history);
            }
        }
        let leading: Vec<WireMessage> = if parts.is_empty() {
            Vec::new()
        } else {
            vec![WireMessage {
                role: "system".to_string(),
                content: parts.join("\n"),
            }]
        };
        leading
            .into_iter()
            .chain(history.into_iter().map(WireMessage::from))
            .collect()
    }

    /// Compose the `messages` of a recap request from a transcript and nothing else.
    ///
    /// A recap re-reads the conversation, so it receives `old` mapped to wire roles and one
    /// trailing user instruction — no persona, no reply-language note, and no post-history
    /// text. Keeping it a function of the transcript alone is what promises a recap can
    /// never carry the card's closing instruction; a change that reached for `self` here
    /// would be the regression to catch.
    fn recap_messages(old: Vec<Message>) -> Vec<WireMessage> {
        let instruction = recap_instruction(&old);
        let mut messages: Vec<WireMessage> = old.into_iter().map(WireMessage::from).collect();
        // The turns first, then the instruction as a trailing user message: ahead of a
        // long transcript the model reads a leading instruction as part of the setup and
        // answers the conversation instead of recapping it, and only after it does it
        // write the sections.
        messages.push(WireMessage {
            role: "user".to_string(),
            content: instruction,
        });
        messages
    }

    /// Build the `chat/completions` request carrying `messages`.
    ///
    /// `messages` is borrowed rather than moved because a streaming request puts
    /// the same conversation to the endpoint twice, for the `stream_options`
    /// retry: walking the `WireMessage` slice again costs less than cloning it.
    ///
    /// # Errors
    /// Returns [`AgentError::Response`] if the request body cannot be serialized.
    fn post(
        &self,
        messages: &[WireMessage],
        options: RequestOptions,
    ) -> Result<reqwest::RequestBuilder, AgentError> {
        let url = format!("{}/chat/completions", self.base_url);
        let body = ChatRequest {
            model: &self.model,
            messages,
            stream: options.stream,
            // Only a streaming request asks for the trailing usage chunk; a
            // non-streaming response already carries `usage` in its body.
            stream_options: (options.stream && options.include_usage).then_some(StreamOptions {
                include_usage: true,
            }),
            reasoning_effort: options.no_reasoning.then_some("none"),
            max_tokens: options.max_tokens,
        };
        let json = serde_json::to_vec(&body)
            .map_err(|error| AgentError::Response(format!("request body: {error}")))?;
        let client = if options.stream {
            &self.stream_client
        } else {
            &self.plain_client
        };
        // `.body()` replaces `.json()`, so the content type `.json()` used to set
        // is set here instead.
        let mut request = client
            .post(&url)
            .header(CONTENT_TYPE, HeaderValue::from_static("application/json"))
            .body(json);
        if let Some(key) = &self.api_key {
            request = request.bearer_auth(key);
        }
        Ok(request)
    }
}

/// A stream that yields one failure: for a request that never left the process.
fn failed(error: AgentError) -> BoxStream<'static, Result<AgentChunk, AgentError>> {
    stream::once(future::ready(Err(error))).boxed()
}

impl Agent for OpenAiAgent {
    fn send(&self, history: Vec<Message>) -> BoxStream<'_, Result<AgentChunk, AgentError>> {
        let messages = self.wire_messages(history);

        if self.stream {
            // The fallback repeats the request without `stream_options`, which some
            // compatible servers reject as an unknown field; a 400 triggers it once.
            let primary = match self.post(
                &messages,
                RequestOptions {
                    stream: true,
                    include_usage: true,
                    no_reasoning: false,
                    max_tokens: None,
                },
            ) {
                Ok(request) => request,
                Err(error) => return failed(error),
            };
            let fallback = match self.post(
                &messages,
                RequestOptions {
                    stream: true,
                    include_usage: false,
                    no_reasoning: false,
                    max_tokens: None,
                },
            ) {
                Ok(request) => request,
                Err(error) => return failed(error),
            };
            stream_deltas(primary, fallback, self.retry_policy)
        } else {
            match self.post(
                &messages,
                RequestOptions {
                    stream: false,
                    include_usage: false,
                    no_reasoning: false,
                    max_tokens: None,
                },
            ) {
                Ok(request) => one_shot(request, self.retry_policy),
                Err(error) => failed(error),
            }
        }
    }

    fn summarize(
        &self,
        old: Vec<Message>,
        max_tokens: usize,
        window: Option<usize>,
    ) -> SummaryFuture<'_> {
        // A transcript too long for the endpoint's window would be refused outright, so
        // the recap is asked for what the request can actually carry.
        let old = match window {
            Some(window) if window > 0 => box_oversize(old, recap_room(window, max_tokens)),
            // A zero endpoint window is unknown, not an unlimited or zero-byte one.
            _ => old,
        };
        let messages = Self::recap_messages(old);
        Box::pin(async move {
            let reasoned = match self.post(
                &messages,
                RequestOptions {
                    stream: false,
                    include_usage: false,
                    no_reasoning: true,
                    max_tokens: Some(max_tokens),
                },
            ) {
                Ok(request) => request,
                Err(error) => {
                    return SummaryOutcome {
                        result: Err(error),
                        retries: Vec::new(),
                    };
                }
            };
            // `reasoning_effort` rides on the OpenAI shape as the app's own addition, so a
            // recap is retried once without it — the `stream_options` fallback, for servers
            // that answer an unknown field with a 400.
            let unreasoned = match self.post(
                &messages,
                RequestOptions {
                    stream: false,
                    include_usage: false,
                    no_reasoning: false,
                    max_tokens: Some(max_tokens),
                },
            ) {
                Ok(request) => request,
                Err(error) => {
                    return SummaryOutcome {
                        result: Err(error),
                        retries: Vec::new(),
                    };
                }
            };
            let attempt = complete_once(reasoned, Some(unreasoned), self.retry_policy).await;
            let result = match attempt.completion {
                Err(error) => Err(error),
                Ok(completion) => {
                    let Completion {
                        text,
                        usage,
                        finish,
                        ..
                    } = completion;
                    if !recap_usable(&text, max_tokens, usage, finish.as_ref()) {
                        Err(AgentError::EmptySummary)
                    } else {
                        Ok((text, usage))
                    }
                }
            };
            SummaryOutcome {
                result,
                retries: attempt.retries,
            }
        })
    }
}

/// Whether a recap that came back may stand in for the turns it replaces.
///
/// A blank one may not, and neither may one that ran the whole `max_tokens` the request was
/// given: a completion ending on the cap was cut off mid-section, and filing half a recap
/// as the conversation's memory loses whatever came after the cut for good — so a cut-off
/// recap takes the same path as a blank one. A `Length` finish reason rejects the recap even
/// when the endpoint omitted usage; other finish reasons retain the blank and usage rules.
#[must_use]
fn recap_usable(
    text: &str,
    max_tokens: usize,
    usage: Option<Usage>,
    finish: Option<&FinishReason>,
) -> bool {
    !text.trim().is_empty()
        && !matches!(finish, Some(FinishReason::Length))
        && !usage.is_some_and(|usage| usage.completion_tokens >= max_tokens)
}

/// One-shot request: send, check status, parse the completion into reply text and the
/// reported usage.
///
/// `retry` is the same request with one invented field dropped, sent once and only when the
/// endpoint answers the first body with a 400 — how a server that rejects a field it does
/// not know is handled. `None` when the body carries no such field.
/// One finished request attempt: its completion or failure, plus every bounded-retry
/// outcome it produced so notices survive even when the request finally failed.
struct CompletionAttempt {
    completion: Result<Completion, AgentError>,
    retries: Vec<RetryOutcome>,
}

/// Turn a final response status and body into the parsed completion or HTTP error,
/// keeping the retry outcomes that led here.
fn finish_completion(
    status: reqwest::StatusCode,
    body: String,
    retries: Vec<RetryOutcome>,
) -> CompletionAttempt {
    let completion = if status.is_success() {
        parse_completion(&body)
    } else {
        Err(AgentError::Http {
            status: status.as_u16(),
            body,
        })
    };
    CompletionAttempt {
        completion,
        retries,
    }
}

/// One request attempt that has not slept for a Retry-After yet, so the caller can
/// yield the retry notice before waiting.
enum CompletionStep {
    Done(CompletionAttempt),
    Retry {
        outcome: RetryOutcome,
        delay: Duration,
        resend: reqwest::RequestBuilder,
    },
}

async fn begin_completion(
    mut request: reqwest::RequestBuilder,
    mut fallback: Option<reqwest::RequestBuilder>,
    retry_policy: RetryPolicy,
) -> CompletionStep {
    let mut retries = Vec::new();
    loop {
        let resend = request.try_clone();
        let response = match request.send().await {
            Ok(response) => response,
            Err(error) => {
                return CompletionStep::Done(CompletionAttempt {
                    completion: Err(error.into()),
                    retries,
                });
            }
        };
        let status = response.status();
        if status == reqwest::StatusCode::BAD_REQUEST
            && let Some(next) = fallback.take()
        {
            request = next;
            continue;
        }
        if !status.is_success() {
            // The bounded retry is decided from the status and headers before the body
            // is read, so no body text is consumed or emitted before the decision.
            let outcome = retry_outcome(
                status.as_u16(),
                response
                    .headers()
                    .get(reqwest::header::RETRY_AFTER)
                    .and_then(|value| value.to_str().ok()),
                retry_policy,
            );
            match outcome {
                RetryOutcome::NoRetry => {}
                RetryOutcome::Retry { delay } => {
                    // A request that cannot be cloned is not retried, and nothing is
                    // announced for a retry that never runs.
                    if let Some(resend) = resend {
                        return CompletionStep::Retry {
                            outcome: RetryOutcome::Retry { delay },
                            delay,
                            resend,
                        };
                    }
                }
                RetryOutcome::Skip { reason } => retries.push(RetryOutcome::Skip { reason }),
            }
        }
        let body = match response_body(response).await {
            Ok(body) => body,
            Err(error) => {
                return CompletionStep::Done(CompletionAttempt {
                    completion: Err(error),
                    retries,
                });
            }
        };
        return CompletionStep::Done(finish_completion(status, body, retries));
    }
}

async fn finish_retry_completion(
    resend: reqwest::RequestBuilder,
    delay: Duration,
    retries: Vec<RetryOutcome>,
) -> CompletionAttempt {
    tokio::time::sleep(delay).await;
    let response = match resend.send().await {
        Ok(response) => response,
        Err(error) => {
            return CompletionAttempt {
                completion: Err(error.into()),
                retries,
            };
        }
    };
    let status = response.status();
    let body = match response_body(response).await {
        Ok(body) => body,
        Err(error) => {
            return CompletionAttempt {
                completion: Err(error),
                retries,
            };
        }
    };
    finish_completion(status, body, retries)
}

/// Run one completion attempt including its optional bounded retry, collecting every
/// retry outcome for callers that only receive the final result (recaps).
async fn complete_once(
    request: reqwest::RequestBuilder,
    fallback: Option<reqwest::RequestBuilder>,
    retry_policy: RetryPolicy,
) -> CompletionAttempt {
    match begin_completion(request, fallback, retry_policy).await {
        CompletionStep::Done(attempt) => attempt,
        CompletionStep::Retry {
            outcome,
            delay,
            resend,
        } => finish_retry_completion(resend, delay, vec![outcome]).await,
    }
}

fn completion_items(items: &mut Vec<Result<AgentChunk, AgentError>>, completion: Completion) {
    let Completion {
        text,
        parts,
        problems,
        usage,
        finish,
    } = completion;
    items.push(Ok(AgentChunk::Delta(text)));
    let mut tool_index = 0;
    for part in parts {
        match part {
            Part::Reasoning { text } => items.push(Ok(AgentChunk::Reasoning(text))),
            Part::ToolCall {
                id,
                name,
                arguments,
            } => {
                items.push(Ok(AgentChunk::ToolCall {
                    index: tool_index,
                    id: Some(id),
                    name: Some(name),
                    arguments,
                }));
                tool_index += 1;
            }
        }
    }
    items.extend(
        problems
            .into_iter()
            .map(|problem| Ok(AgentChunk::PartProblem(problem))),
    );
    if let Some(usage) = usage {
        items.push(Ok(AgentChunk::Usage(usage)));
    }
    if let Some(reason) = finish {
        items.push(Ok(AgentChunk::Finish(reason)));
    }
}

fn attempt_stream(
    attempt: CompletionAttempt,
) -> BoxStream<'static, Result<AgentChunk, AgentError>> {
    let mut items: Vec<Result<AgentChunk, AgentError>> = attempt
        .retries
        .into_iter()
        .map(|outcome| Ok(AgentChunk::Retry(outcome)))
        .collect();
    match attempt.completion {
        Err(error) => items.push(Err(error)),
        Ok(completion) => completion_items(&mut items, completion),
    }
    stream::iter(items).boxed()
}

/// Non-streaming reply as a stream: retry notices, then the whole text, the typed parts
/// it carried, any part problems, its usage, and its finish reason. A scheduled retry
/// is yielded before the sleep so the user sees why the reply is waiting.
fn one_shot(
    request: reqwest::RequestBuilder,
    retry_policy: RetryPolicy,
) -> BoxStream<'static, Result<AgentChunk, AgentError>> {
    stream::once(begin_completion(request, None, retry_policy))
        .flat_map(|step| match step {
            CompletionStep::Done(attempt) => attempt_stream(attempt),
            CompletionStep::Retry {
                outcome,
                delay,
                resend,
            } => {
                let notice = stream::iter(vec![Ok(AgentChunk::Retry(outcome))]);
                let continuation = stream::once(async move {
                    finish_retry_completion(resend, delay, Vec::new()).await
                })
                .flat_map(attempt_stream);
                notice.chain(continuation).boxed()
            }
        })
        .boxed()
}

/// Streaming request: send, then decode the `text/event-stream` body into deltas
/// and the reported usage.
///
/// A non-2xx response yields a single [`AgentError::Http`] item, after one retry
/// without `stream_options` when the endpoint rejected the first body with a 400; a
/// transport error yields a single [`AgentError::Request`] item. Otherwise each
/// decoded item is yielded as it arrives, and the body is dropped as soon as
/// `[DONE]` is decoded instead of waiting for the socket to close.
enum StreamOpenStep {
    Ready(Vec<RetryOutcome>, reqwest::Response),
    Retry {
        outcome: RetryOutcome,
        delay: Duration,
        resend: reqwest::RequestBuilder,
    },
    Failed(Vec<RetryOutcome>, AgentError),
}

async fn begin_stream(
    mut request: reqwest::RequestBuilder,
    mut fallback: Option<reqwest::RequestBuilder>,
    retry_policy: RetryPolicy,
) -> StreamOpenStep {
    let mut events = Vec::new();
    loop {
        let resend = request.try_clone();
        let response = match request.send().await {
            Ok(response) => response,
            Err(error) => return StreamOpenStep::Failed(events, error.into()),
        };
        let status = response.status();
        if status == reqwest::StatusCode::BAD_REQUEST
            && let Some(next) = fallback.take()
        {
            // Some compatible servers reject the `stream_options` field OpenAI
            // invented; retry once without it before reporting the failure.
            request = next;
            continue;
        }
        if !status.is_success() {
            // The bounded retry is decided from the status and headers before the body
            // is read, so no body text is consumed or emitted before the decision.
            let outcome = retry_outcome(
                status.as_u16(),
                response
                    .headers()
                    .get(reqwest::header::RETRY_AFTER)
                    .and_then(|value| value.to_str().ok()),
                retry_policy,
            );
            match outcome {
                RetryOutcome::NoRetry => {}
                RetryOutcome::Retry { delay } => {
                    // A request that cannot be cloned is not retried, and nothing is
                    // announced for a retry that never runs.
                    if let Some(resend) = resend {
                        return StreamOpenStep::Retry {
                            outcome: RetryOutcome::Retry { delay },
                            delay,
                            resend,
                        };
                    }
                }
                RetryOutcome::Skip { reason } => events.push(RetryOutcome::Skip { reason }),
            }
        }
        if !status.is_success() {
            let body = match response_body(response).await {
                Ok(body) => body,
                Err(error) => return StreamOpenStep::Failed(events, error),
            };
            return StreamOpenStep::Failed(
                events,
                AgentError::Http {
                    status: status.as_u16(),
                    body,
                },
            );
        }
        return StreamOpenStep::Ready(events, response);
    }
}

async fn finish_stream_retry(
    resend: reqwest::RequestBuilder,
    delay: Duration,
) -> Result<reqwest::Response, AgentError> {
    tokio::time::sleep(delay).await;
    let response = resend.send().await?;
    let status = response.status();
    if !status.is_success() {
        let body = response_body(response).await?;
        return Err(AgentError::Http {
            status: status.as_u16(),
            body,
        });
    }
    Ok(response)
}

fn retry_chunks(events: Vec<RetryOutcome>) -> Vec<Result<AgentChunk, AgentError>> {
    events
        .into_iter()
        .map(|outcome| Ok(AgentChunk::Retry(outcome)))
        .collect()
}

fn stream_deltas(
    primary: reqwest::RequestBuilder,
    fallback: reqwest::RequestBuilder,
    retry_policy: RetryPolicy,
) -> BoxStream<'static, Result<AgentChunk, AgentError>> {
    stream::once(begin_stream(primary, Some(fallback), retry_policy))
        .flat_map(|step| match step {
            StreamOpenStep::Failed(events, error) => {
                let mut items = retry_chunks(events);
                items.push(Err(error));
                stream::iter(items).boxed()
            }
            StreamOpenStep::Ready(events, response) => {
                let items = retry_chunks(events);
                stream::iter(items).chain(decoded_stream(response)).boxed()
            }
            StreamOpenStep::Retry {
                outcome,
                delay,
                resend,
            } => {
                let notice = stream::iter(vec![Ok(AgentChunk::Retry(outcome))]);
                let continuation = stream::once(
                    async move { finish_stream_retry(resend, delay).await },
                )
                .flat_map(|result| match result {
                    Ok(response) => decoded_stream(response),
                    Err(error) => stream::once(future::ready(Err(error))).boxed(),
                });
                notice.chain(continuation).boxed()
            }
        })
        .boxed()
}

struct SseState {
    response: reqwest::Response,
    decoder: SseDecoder,
    pending: VecDeque<Result<AgentChunk, AgentError>>,
    done: bool,
}

/// Decode a response body into streamed items, stopping at `[DONE]` or a body error
/// instead of waiting for the connection to close.
fn decoded_stream(
    response: reqwest::Response,
) -> BoxStream<'static, Result<AgentChunk, AgentError>> {
    let state = SseState {
        response,
        decoder: SseDecoder::new(),
        pending: VecDeque::new(),
        done: false,
    };

    stream::unfold(state, |mut state| async move {
        loop {
            if let Some(item) = state.pending.pop_front() {
                return Some((item, state));
            }
            if state.done || state.decoder.is_finished() {
                return None;
            }
            match state.response.chunk().await {
                Ok(Some(bytes)) => {
                    let (items, stop) = feed(&mut state.decoder, Some(&bytes));
                    state.pending.extend(items);
                    state.done = stop;
                }
                Ok(None) => {
                    let (items, _stop) = feed(&mut state.decoder, None);
                    state.pending.extend(items);
                    state.done = true;
                }
                Err(error) => {
                    state.pending.push_back(Err(AgentError::Request(error)));
                    state.done = true;
                }
            }
        }
    })
    .boxed()
}

/// Feed one body chunk (`None` = the body ended) to `decoder`. Returns the decoded
/// items and whether the source can be dropped: `[DONE]`, a body error, or the end
/// of the body each stop it.
fn feed(
    decoder: &mut SseDecoder,
    chunk: Option<&[u8]>,
) -> (Vec<Result<AgentChunk, AgentError>>, bool) {
    match chunk {
        Some(bytes) => {
            let items = decoder.push(bytes);
            let finished = decoder.is_finished();
            (items, finished)
        }
        None => (decoder.finish(), true),
    }
}

/// Offline placeholder that echoes the most recent user message as a single delta.
pub struct EchoAgent {
    /// The recap stand-in taken from the language table: the placeholder has no
    /// endpoint to summarize with.
    recap: &'static str,
}

impl Agent for EchoAgent {
    fn send(&self, history: Vec<Message>) -> BoxStream<'_, Result<AgentChunk, AgentError>> {
        stream::once(async move {
            let last = history
                .iter()
                .rev()
                .find(|message| message.role == Role::User)
                .map(|message| message.content.clone())
                .unwrap_or_default();
            Ok(AgentChunk::Delta(format!("echo: {last}")))
        })
        .boxed()
    }

    fn summarize(
        &self,
        _old: Vec<Message>,
        _max_tokens: usize,
        _window: Option<usize>,
    ) -> SummaryFuture<'_> {
        Box::pin(future::ready(SummaryOutcome {
            result: Ok((self.recap.to_string(), None)),
            retries: Vec::new(),
        }))
    }
}

/// Incremental `text/event-stream` decoder with no HTTP dependency.
///
/// Byte chunks are not line-aligned, so complete lines are buffered. `data:` lines
/// are accumulated until the blank event separator, then joined with newlines as the
/// SSE format requires. One event can produce a delta, usage, and a finish reason;
/// `[DONE]` finishes the decoder and EOF finishes any pending event normally.
#[derive(Debug, Default)]
pub struct SseDecoder {
    buffer: Vec<u8>,
    event_data: Vec<u8>,
    event_has_data: bool,
    finished: bool,
}

impl SseDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether `[DONE]` or EOF has finished the decoder. A finished decoder ignores
    /// further input, and its caller can stop reading the body.
    #[must_use]
    pub fn is_finished(&self) -> bool {
        self.finished
    }

    /// Record an oversize decoder input as a visible response error and stop reading.
    fn fail(&mut self, out: &mut Vec<Result<AgentChunk, AgentError>>, message: &str) {
        self.buffer.clear();
        self.event_data.clear();
        self.event_has_data = false;
        self.finished = true;
        out.push(Err(AgentError::Response(message.to_string())));
    }

    /// Feed the next chunk of bytes, returning every item decoded from complete
    /// events. A partial trailing line remains buffered until its newline arrives.
    /// Complete lines are consumed directly from the incoming slice, so a large chunk
    /// containing many valid lines does not get mistaken for one oversize line.
    pub fn push(&mut self, bytes: &[u8]) -> Vec<Result<AgentChunk, AgentError>> {
        if self.finished {
            return Vec::new();
        }

        let mut out = Vec::new();
        let mut remaining = bytes;
        loop {
            let newline = remaining.iter().position(|&byte| byte == b'\n');
            let (line_bytes, consumed) = match newline {
                Some(offset) => (&remaining[..offset], offset + 1),
                None => (remaining, remaining.len()),
            };
            if self.buffer.len().saturating_add(line_bytes.len()) > MAX_SSE_LINE_BYTES {
                self.fail(
                    &mut out,
                    &format!("SSE line exceeds {MAX_SSE_LINE_BYTES} bytes"),
                );
                return out;
            }
            if newline.is_none() {
                self.buffer.extend_from_slice(line_bytes);
                return out;
            }

            self.buffer.extend_from_slice(line_bytes);
            let mut line = std::mem::take(&mut self.buffer);
            if line.last() == Some(&b'\r') {
                line.pop();
            }
            let done = self.consume_line(&line, &mut out);
            if done || self.finished {
                self.buffer.clear();
                self.event_data.clear();
                self.event_has_data = false;
                self.finished = true;
                return out;
            }
            remaining = &remaining[consumed..];
        }
    }

    /// Decode the unterminated tail and dispatch any pending event at EOF. No
    /// `[DONE]` marker is required: the end of the body is a normal finish.
    pub fn finish(&mut self) -> Vec<Result<AgentChunk, AgentError>> {
        if self.finished {
            return Vec::new();
        }
        let mut out = Vec::new();
        if !self.buffer.is_empty() {
            let mut line = std::mem::take(&mut self.buffer);
            if line.len() > MAX_SSE_LINE_BYTES {
                self.fail(
                    &mut out,
                    &format!("SSE line exceeds {MAX_SSE_LINE_BYTES} bytes"),
                );
                return out;
            }
            if line.last() == Some(&b'\r') {
                line.pop();
            }
            if self.consume_line(&line, &mut out) || self.finished {
                self.finished = true;
                return out;
            }
        }
        self.dispatch_event(&mut out);
        self.finished = true;
        out
    }

    /// Consume one SSE field line. Blank lines dispatch the accumulated event;
    /// comments and non-`data` fields are ignored. The return value means `[DONE]`.
    fn consume_line(&mut self, line: &[u8], out: &mut Vec<Result<AgentChunk, AgentError>>) -> bool {
        if line.is_empty() {
            return self.dispatch_event(out);
        }
        if line[0] == b':' {
            return false;
        }
        let Some(colon) = line.iter().position(|&byte| byte == b':') else {
            return false;
        };
        let name = &line[..colon];
        let mut value = &line[colon + 1..];
        if value.first() == Some(&b' ') {
            value = &value[1..];
        }
        if name != b"data" {
            return false;
        }
        // Some providers put [DONE] on the next data line without an empty
        // separator. Flush the preceding event, then honor the marker; ordinary
        // multiline JSON data still accumulates below.
        if std::str::from_utf8(value).is_ok_and(|value| value.trim() == "[DONE]") {
            if self.event_has_data {
                self.dispatch_event(out);
            }
            return true;
        }
        let additional = usize::from(self.event_has_data).saturating_add(value.len());
        if self.event_data.len().saturating_add(additional) > MAX_SSE_EVENT_BYTES {
            self.fail(
                out,
                &format!("SSE event exceeds {MAX_SSE_EVENT_BYTES} bytes"),
            );
            return false;
        }
        if self.event_has_data {
            self.event_data.push(b'\n');
        }
        self.event_data.extend_from_slice(value);
        self.event_has_data = true;
        false
    }

    /// Decode one complete event. Multiple `data:` fields have already been joined
    /// with `\n`; malformed UTF-8 or JSON remains a visible response error.
    fn dispatch_event(&mut self, out: &mut Vec<Result<AgentChunk, AgentError>>) -> bool {
        if !self.event_has_data {
            return false;
        }
        let data = std::mem::take(&mut self.event_data);
        self.event_has_data = false;
        let Ok(text) = std::str::from_utf8(&data) else {
            out.push(Err(AgentError::Response(
                "invalid UTF-8 in SSE data".to_string(),
            )));
            return false;
        };
        let text = text.trim();
        if text.is_empty() {
            return false;
        }
        if text == "[DONE]" {
            return true;
        }
        out.extend(decode_event(text));
        false
    }
}

/// Decode one JSON event into all of its display items. Delta, reasoning, tool-call
/// fragments, part problems, and usage are all retained when a provider attaches them
/// to the same chunk; finish is last.
fn decode_event(text: &str) -> Vec<Result<AgentChunk, AgentError>> {
    match serde_json::from_str::<SseChunk>(text) {
        Ok(chunk) => {
            let mut items = Vec::new();
            let mut finish = None;
            if let Some(choice) = chunk.choices.into_iter().next() {
                let delta = choice.delta;
                if let Some(content) = &delta.content {
                    let (text, problems) = content_text_and_problems(content);
                    if !text.is_empty() {
                        items.push(Ok(AgentChunk::Delta(text)));
                    }
                    items.extend(
                        problems
                            .into_iter()
                            .map(|problem| Ok(AgentChunk::PartProblem(problem))),
                    );
                }
                if let Some(reasoning) = delta_reasoning(&delta) {
                    items.push(Ok(AgentChunk::Reasoning(reasoning)));
                }
                if let Some(calls) = delta.tool_calls {
                    items.extend(calls.into_iter().map(|call| match tool_call_chunk(&call) {
                        Some(chunk) => Ok(chunk),
                        None => Ok(AgentChunk::PartProblem("malformed tool call".to_string())),
                    }));
                }
                finish = choice.finish_reason;
            }
            if let Some(usage) = chunk.usage {
                items.push(Ok(AgentChunk::Usage(usage)));
            }
            if let Some(reason) = finish {
                items.push(Ok(AgentChunk::Finish(parse_finish_reason(reason))));
            }
            items
        }
        Err(error) => vec![Err(AgentError::Response(error.to_string()))],
    }
}

/// Decode a `content` value — a plain string or an array of content parts — into the
/// text it contributes and the problems its unsupported or malformed parts raise.
/// Text parts contribute their text; every other part type is reported by name and
/// never guessed at, so one bad part costs only itself.
fn content_text_and_problems(content: &serde_json::Value) -> (String, Vec<String>) {
    if let Some(text) = content.as_str() {
        return (text.to_string(), Vec::new());
    }
    let Some(parts) = content.as_array() else {
        return (String::new(), vec!["malformed content".to_string()]);
    };
    let mut text = String::new();
    let mut problems = Vec::new();
    for part in parts {
        match part {
            serde_json::Value::Object(object) => {
                match object.get("type").and_then(serde_json::Value::as_str) {
                    Some("text") => match object.get("text").and_then(serde_json::Value::as_str) {
                        Some(part_text) => text.push_str(part_text),
                        None => problems.push("malformed content part".to_string()),
                    },
                    Some(other) => {
                        problems.push(format!("unsupported content part type \"{other}\""))
                    }
                    None => problems.push("malformed content part".to_string()),
                }
            }
            _ => problems.push("malformed content part".to_string()),
        }
    }
    (text, problems)
}

/// The reasoning a streaming delta exposed, under whichever of the two spellings
/// endpoints use it; `reasoning` wins when a provider sends both.
fn delta_reasoning(delta: &SseDelta) -> Option<String> {
    delta
        .reasoning
        .as_ref()
        .filter(|reasoning| !reasoning.is_empty())
        .or(delta.reasoning_content.as_ref().filter(|r| !r.is_empty()))
        .cloned()
}

/// One streamed `tool_calls` fragment as a chunk: the call's `index` ties fragments
/// of the same call together. An entry that is not an object, whose `function` is
/// present but not an object, or whose `index` does not fit in `usize` is malformed and
/// reported as `None`; an absent or non-numeric `index` keeps the default of zero.
fn tool_call_chunk(value: &serde_json::Value) -> Option<AgentChunk> {
    let object = value.as_object()?;
    let index = match object.get("index").and_then(serde_json::Value::as_u64) {
        Some(raw) => usize::try_from(raw).ok()?,
        None => 0,
    };
    let id = object
        .get("id")
        .and_then(serde_json::Value::as_str)
        .map(str::to_string);
    let (name, arguments) = match object.get("function") {
        None => (None, String::new()),
        Some(function) => {
            let function = function.as_object()?;
            (
                function
                    .get("name")
                    .and_then(serde_json::Value::as_str)
                    .map(str::to_string),
                function
                    .get("arguments")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or_default()
                    .to_string(),
            )
        }
    };
    Some(AgentChunk::ToolCall {
        index,
        id,
        name,
        arguments,
    })
}

/// One complete `tool_calls` entry as data: its id, its function name, and the raw
/// JSON arguments string exactly as the endpoint sent it. An entry that is not an
/// object with a function object is malformed and reported as `None`.
fn tool_call_data(value: &serde_json::Value) -> Option<(String, String, String)> {
    let object = value.as_object()?;
    let function = object.get("function")?.as_object()?;
    let id = object
        .get("id")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default()
        .to_string();
    let name = function
        .get("name")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default()
        .to_string();
    let arguments = function
        .get("arguments")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default()
        .to_string();
    Some((id, name, arguments))
}

fn parse_finish_reason(reason: String) -> FinishReason {
    match reason.as_str() {
        "stop" => FinishReason::Stop,
        "length" => FinishReason::Length,
        "content_filter" => FinishReason::ContentFilter,
        _ => FinishReason::Other(reason),
    }
}

#[derive(Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    messages: &'a [WireMessage],
    #[serde(skip_serializing_if = "is_false")]
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    stream_options: Option<StreamOptions>,
    /// `reasoning_effort: "none"`, sent on the recap request alone. A recap is a re-reading
    /// task, and on a thinking endpoint the reasoning runs to the recap's own `max_tokens`
    /// and answers with no recap at all — measured on a llama.cpp-style server, where one
    /// such request spent all 256 of its cap thinking and emitted nothing. Chat requests
    /// keep their reasoning: there it is part of how the reply is written, not overhead on
    /// the way to it. Provider-compat caveat as with `stream_options`: the key is not in the
    /// OpenAI schema every compatible server implements, so a 400 retries without it.
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<usize>,
}

/// `stream_options.include_usage`: the streaming endpoint must report usage in a
/// final chunk. Provider-compat caveat: OpenAI invented the key, and some
/// OpenAI-compatible servers (older llama.cpp and Ollama `/v1` shims, a few
/// proxies) reject a request body that carries an unknown `stream_options`, so
/// the app keeps the chars/4 estimate as its fallback whenever no usage arrives.
#[derive(Serialize)]
struct StreamOptions {
    include_usage: bool,
}

fn is_false(value: &bool) -> bool {
    !*value
}

#[derive(Clone, Serialize, Deserialize)]
struct WireMessage {
    role: String,
    content: String,
}

impl From<Message> for WireMessage {
    fn from(message: Message) -> Self {
        let role = match message.role {
            Role::User => "user",
            Role::Agent => "assistant",
            Role::System | Role::Summary => "system",
        };
        Self {
            role: role.to_string(),
            content: message.content,
        }
    }
}

#[derive(Deserialize)]
struct ChatResponse {
    choices: Vec<Choice>,
    #[serde(default)]
    usage: Option<Usage>,
}

#[derive(Deserialize)]
struct Choice {
    message: ResponseMessage,
    #[serde(default)]
    finish_reason: Option<String>,
}

/// One completion message as it arrives on the wire: `content` is a string or an
/// array of content parts, `reasoning`/`reasoning_content` are the two spellings
/// endpoints use for exposed reasoning, and `tool_calls` is a list of calls kept as
/// data. Unknown fields stay ignored everywhere on decode.
#[derive(Deserialize)]
struct ResponseMessage {
    #[serde(default)]
    content: Option<serde_json::Value>,
    #[serde(default)]
    reasoning: Option<String>,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<serde_json::Value>>,
}

/// Streaming chunk shape: `choices[].delta.content`, `choices[].finish_reason`, and
/// `usage` are read; unknown fields stay ignored, and missing/null content skips.
#[derive(Deserialize)]
struct SseChunk {
    #[serde(default)]
    choices: Vec<SseChoice>,
    #[serde(default)]
    usage: Option<Usage>,
}

#[derive(Deserialize)]
struct SseChoice {
    #[serde(default)]
    delta: SseDelta,
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(Deserialize, Default)]
struct SseDelta {
    #[serde(default)]
    content: Option<serde_json::Value>,
    #[serde(default)]
    reasoning: Option<String>,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<serde_json::Value>>,
}

/// What one completion body decoded into: the reply text, the typed parts captured
/// alongside it, the problems any unsupported or malformed parts raised, and the
/// token usage the server reported with it.
pub struct Completion {
    pub text: String,
    pub parts: Vec<Part>,
    pub problems: Vec<String>,
    pub usage: Option<Usage>,
    pub finish: Option<FinishReason>,
}

/// Fold one completion message into its text, typed parts, and part problems: the
/// content value contributes text (and any unsupported-part problems), exposed
/// reasoning becomes one [`Part::Reasoning`], and every well-formed `tool_calls`
/// entry becomes one [`Part::ToolCall`].
fn completion_from_message(message: ResponseMessage) -> Completion {
    let (text, mut problems) = match &message.content {
        Some(content) => content_text_and_problems(content),
        None => (String::new(), Vec::new()),
    };
    let mut parts = Vec::new();
    let reasoning = message
        .reasoning
        .filter(|reasoning| !reasoning.is_empty())
        .or(message.reasoning_content.filter(|r| !r.is_empty()));
    if let Some(reasoning) = reasoning {
        parts.push(Part::Reasoning { text: reasoning });
    }
    if let Some(calls) = message.tool_calls {
        for call in calls {
            match tool_call_data(&call) {
                Some((id, name, arguments)) => parts.push(Part::ToolCall {
                    id,
                    name,
                    arguments,
                }),
                None => problems.push("malformed tool call".to_string()),
            }
        }
    }
    Completion {
        text,
        parts,
        problems,
        usage: None,
        finish: None,
    }
}

/// Parse an OpenAI-style completion body into the assistant's text, the typed parts
/// captured alongside it, and the token usage the server reported with it.
///
/// # Errors
/// Returns [`AgentError::Response`] when the body is not valid JSON or carries no
/// completion choices.
pub fn parse_completion(body: &str) -> Result<Completion, AgentError> {
    let response: ChatResponse =
        serde_json::from_str(body).map_err(|error| AgentError::Response(error.to_string()))?;
    let choice = response
        .choices
        .into_iter()
        .next()
        .ok_or_else(|| AgentError::Response("no completion choices in response".to_string()))?;
    let finish = choice.finish_reason.map(parse_finish_reason);
    let mut completion = completion_from_message(choice.message);
    completion.usage = response.usage;
    completion.finish = finish;
    Ok(completion)
}

#[cfg(test)]
mod tests {
    use futures::executor::block_on;

    use super::*;

    const SAMPLE: &str = r#"{
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hello there"},
                "finish_reason": "stop"
            }
        ]
    }"#;

    /// The same completion body with the server's top-level `usage` block.
    const SAMPLE_WITH_USAGE: &str = r#"{
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hello there"},
                "finish_reason": "stop"
            }
        ],
        "usage": {"prompt_tokens": 31, "completion_tokens": 12, "total_tokens": 43}
    }"#;

    /// Build a realistic OpenAI streaming chunk carrying `content`.
    fn chunk(content: &str) -> String {
        format!(
            r#"{{"id":"chatcmpl-1","object":"chat.completion.chunk","created":1700000000,"model":"llama3","choices":[{{"index":0,"delta":{{"content":"{content}"}},"finish_reason":null}}]}}"#
        )
    }

    /// Feed `bytes` to a fresh decoder and collect everything it decodes.
    fn decode(bytes: &[u8]) -> Vec<Result<AgentChunk, AgentError>> {
        SseDecoder::new().push(bytes)
    }

    /// Project decoded items down to their delta texts.
    fn texts(items: Vec<Result<AgentChunk, AgentError>>) -> Vec<String> {
        items
            .into_iter()
            .map(|item| match item.expect("item") {
                AgentChunk::Delta(text) => text,
                AgentChunk::Reasoning(text) => panic!("unexpected reasoning item: {text}"),
                AgentChunk::ToolCall { .. } => panic!("unexpected tool-call item"),
                AgentChunk::PartProblem(problem) => panic!("unexpected part problem: {problem}"),
                AgentChunk::Retry(_) => panic!("unexpected retry item"),
                AgentChunk::Usage(usage) => panic!("unexpected usage item: {usage:?}"),
                AgentChunk::Finish(reason) => panic!("unexpected finish item: {reason:?}"),
            })
            .collect()
    }

    /// Collect only the `Ok` delta texts from a decode result.
    fn deltas(bytes: &[u8]) -> Vec<String> {
        texts(decode(bytes))
    }

    #[test]
    fn parse_completion_extracts_the_message() {
        assert_eq!(parse_completion(SAMPLE).unwrap().text, "Hello there");
    }

    #[test]
    fn parse_completion_rejects_malformed_json() {
        assert!(matches!(
            parse_completion("{not json"),
            Err(AgentError::Response(_))
        ));
    }

    #[test]
    fn parse_completion_rejects_empty_choices() {
        assert!(matches!(
            parse_completion(r#"{"choices": []}"#),
            Err(AgentError::Response(_))
        ));
    }

    #[test]
    fn parse_completion_reads_the_reported_totals() {
        let completion = parse_completion(SAMPLE_WITH_USAGE).unwrap();

        assert_eq!(completion.text, "Hello there");
        assert_eq!(
            completion.usage,
            Some(Usage {
                prompt_tokens: 31,
                completion_tokens: 12,
                total_tokens: 43,
                prompt_tokens_details: None,
            })
        );
    }

    #[test]
    fn parse_completion_without_usage_reports_none() {
        assert_eq!(parse_completion(SAMPLE).unwrap().usage, None);
    }

    #[test]
    fn parse_completion_reads_the_prompt_cache() {
        let body = r#"{
            "choices": [{"message": {"role": "assistant", "content": "Hello there"}}],
            "usage": {"prompt_tokens": 31, "completion_tokens": 12, "total_tokens": 43, "prompt_tokens_details": {"cached_tokens": 24}}
        }"#;
        let completion = parse_completion(body).unwrap();

        assert_eq!(completion.text, "Hello there");
        assert_eq!(
            completion
                .usage
                .expect("usage reported")
                .prompt_tokens_details,
            Some(PromptCache { cached_tokens: 24 })
        );
    }

    #[test]
    fn typed_content_parts_round_trip_and_unsupported_parts_are_reported() {
        // A non-streaming reply whose content is an array of parts, with exposed
        // reasoning and a tool call: the text parts contribute text, the reasoning
        // and the call become typed parts, and the unsupported image part is
        // reported by name without costing the valid parts.
        let body = r#"{
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "Let me check"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}}
                    ],
                    "reasoning": "The user wants the weather",
                    "tool_calls": [
                        {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}
                    ]
                }
            }]
        }"#;
        let completion = parse_completion(body).unwrap();

        assert_eq!(completion.text, "Let me check");
        assert_eq!(
            completion.parts,
            vec![
                Part::Reasoning {
                    text: "The user wants the weather".to_string(),
                },
                Part::ToolCall {
                    id: "call_1".to_string(),
                    name: "get_weather".to_string(),
                    arguments: "{\"city\": \"Paris\"}".to_string(),
                },
            ]
        );
        assert_eq!(
            completion.problems,
            vec!["unsupported content part type \"image_url\""]
        );

        // The typed parts survive a serialize/deserialize round trip unchanged ...
        let message = Message {
            role: Role::Agent,
            content: completion.text.clone(),
            parts: completion.parts.clone(),
        };
        let json = serde_json::to_string(&message.parts).unwrap();
        let back: Vec<Part> = serde_json::from_str(&json).unwrap();
        assert_eq!(back, message.parts);

        // ... but they never ride the wire: a turn with parts still serializes as the
        // plain string-content shape it always had.
        let wire = serde_json::to_string(&WireMessage::from(message)).unwrap();
        assert_eq!(wire, r#"{"role":"assistant","content":"Let me check"}"#);

        // A streaming reply decodes the same shapes: a content array with an
        // unsupported part, reasoning, and a tool-call fragment arrive as their
        // chunks, and the unsupported part is reported.
        let events = format!(
            "data: {}\n\ndata: {}\n\n",
            r#"{"choices":[{"index":0,"delta":{"content":[{"type":"text","text":"Hi"},{"type":"image_url"}],"reasoning":"thinking"},"finish_reason":null}]}"#,
            r#"{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"get_weather","arguments":""}}]},"finish_reason":null}]}"#
        );
        let chunks: Vec<AgentChunk> = decode(events.as_bytes())
            .into_iter()
            .map(|item| item.expect("item"))
            .collect();

        assert!(
            chunks
                .iter()
                .any(|chunk| matches!(chunk, AgentChunk::Delta(text) if text == "Hi"))
        );
        assert!(chunks.iter().any(|chunk| matches!(
            chunk,
            AgentChunk::PartProblem(problem)
                if problem == "unsupported content part type \"image_url\""
        )));
        assert!(
            chunks
                .iter()
                .any(|chunk| matches!(chunk, AgentChunk::Reasoning(text) if text == "thinking"))
        );
        assert!(chunks.iter().any(|chunk| matches!(
            chunk,
            AgentChunk::ToolCall { index: 0, id, name, arguments }
                if id.as_deref() == Some("call_1")
                    && name.as_deref() == Some("get_weather")
                    && arguments.is_empty()
        )));
    }

    #[test]
    fn wire_message_maps_the_agent_role_to_assistant() {
        let message = Message {
            parts: Vec::new(),
            role: Role::Agent,
            content: "x".to_string(),
        };
        assert_eq!(WireMessage::from(message).role, "assistant");
    }

    #[test]
    fn wire_message_maps_the_summary_role_to_system() {
        let message = Message {
            parts: Vec::new(),
            role: Role::Summary,
            content: "recap".to_string(),
        };
        assert_eq!(WireMessage::from(message).role, "system");
    }

    #[test]
    fn a_recap_over_an_older_recap_is_asked_to_fold_the_two() {
        let history = vec![
            Message {
                parts: Vec::new(),
                role: Role::Summary,
                content: "older recap".to_string(),
            },
            Message {
                parts: Vec::new(),
                role: Role::User,
                content: "hi".to_string(),
            },
        ];
        let instruction = recap_instruction(&history);

        assert!(instruction.ends_with(RECAP_INSTRUCTION));
        assert_ne!(instruction, RECAP_INSTRUCTION);
    }

    #[test]
    fn a_first_recap_is_asked_for_the_sections_alone() {
        let history = vec![Message {
            parts: Vec::new(),
            role: Role::User,
            content: "hi".to_string(),
        }];
        assert_eq!(recap_instruction(&history), RECAP_INSTRUCTION);
        assert_eq!(recap_instruction(&[]), RECAP_INSTRUCTION);
    }

    /// A turn whose body estimates to `tokens` tokens under the app's own estimate.
    fn turn(role: Role, tokens: usize) -> Message {
        Message {
            parts: Vec::new(),
            role,
            content: "x".repeat(tokens * 4),
        }
    }

    /// The number an omission marker reports, or `None` for a body carrying none.
    fn omitted(body: &str) -> Option<usize> {
        let tail = body.split("[… ").nth(1)?.split(" tokens omitted").next()?;
        tail.parse().ok()
    }

    /// The bodies of a history, compared as a unit.
    fn bodies(messages: &[Message]) -> Vec<String> {
        messages
            .iter()
            .map(|message| message.content.clone())
            .collect()
    }

    #[test]
    fn a_transcript_inside_the_window_is_handed_over_unchanged() {
        let old = vec![
            turn(Role::User, 40),
            turn(Role::Agent, 60),
            turn(Role::User, 20),
        ];
        let before = bodies(&old);
        let after = box_oversize(old, 1200);

        assert_eq!(
            bodies(&after),
            before,
            "a fitting transcript is not touched"
        );
    }

    #[test]
    fn one_giant_turn_is_boxed_and_its_neighbours_survive() {
        let old = vec![
            turn(Role::User, 30),
            turn(Role::Agent, 5000),
            turn(Role::User, 30),
            turn(Role::Agent, 40),
        ];
        let room = 1200;
        let after = box_oversize(old, room);

        assert!(
            estimate_tokens(&after) <= room,
            "the boxed transcript must fit the room it was given"
        );
        assert_eq!(estimate_text_tokens(&after[0].content), 30);
        assert_eq!(estimate_text_tokens(&after[2].content), 30);
        assert_eq!(estimate_text_tokens(&after[3].content), 40);
        assert!(
            estimate_text_tokens(&after[1].content) < 5000,
            "the giant turn is what pays for the room"
        );
        assert!(omitted(&after[1].content).is_some());
    }

    #[test]
    fn oversize_boxing_selects_largest_turn() {
        let old = vec![
            turn(Role::User, 100),
            turn(Role::Agent, 500),
            turn(Role::User, 300),
            turn(Role::Agent, 100),
        ];
        let after = box_oversize(old, 1000);

        assert!(
            omitted(&after[1].content).is_some(),
            "the largest eligible turn pays for the room"
        );
        assert_eq!(
            estimate_text_tokens(&after[2].content),
            300,
            "the smaller eligible turn survives when one box is enough"
        );

        let tied = vec![
            turn(Role::User, 300),
            turn(Role::Agent, 300),
            turn(Role::User, 10),
        ];
        let after_tied = box_oversize(tied, 600);
        assert!(
            omitted(&after_tied[0].content).is_some(),
            "equal sizes choose the earliest turn deterministically"
        );
        assert_eq!(
            estimate_text_tokens(&after_tied[1].content),
            300,
            "the later equal-sized turn is not boxed first"
        );
    }

    #[test]
    fn the_marker_names_the_tokens_it_removed() {
        let body = "x".repeat(4000);
        let boxed = box_body(&body, 300);
        let removed = omitted(&boxed).expect("a boxed body names its omission");

        assert!(removed > 0, "the omission is worth reporting");
        assert!(
            removed < estimate_text_tokens(&body),
            "the count reports part of the body, not all of it"
        );
    }

    #[test]
    fn a_boxed_turn_keeps_its_opening_and_its_closing() {
        let mut body = String::from("OPENING LINES of the pasted file\n");
        body.push_str(&"x".repeat(4000));
        body.push_str("\nclosing line of the pasted file");
        let boxed = box_body(&body, 300);

        assert!(boxed.starts_with("OPENING LINES"));
        assert!(boxed.ends_with("closing line of the pasted file"));
        assert!(
            estimate_text_tokens(&boxed) <= 300,
            "the allowance is a bound that holds, marker included"
        );
    }

    #[test]
    fn boxing_a_turn_over_its_allowance_never_grows_it() {
        let bodies = std::iter::once("a".repeat(400))
            .chain((68usize..=120).map(|len| "a".repeat(len)))
            .chain((16usize..=80).map(|len| "漢".repeat(len)));
        for body in bodies {
            let before = estimate_text_tokens(&body);
            for allowance in MARKER_ROOM..before {
                let boxed = box_body(&body, allowance);
                let after = estimate_text_tokens(&boxed);
                assert!(
                    after <= allowance,
                    "allowance {allowance}, original {before}: boxed estimate {after} exceeds it"
                );
                assert!(
                    after < before,
                    "allowance {allowance}, original {before}: boxed estimate {after} did not shrink"
                );
            }
        }
    }

    #[test]
    fn boxing_stops_when_no_turn_is_over_its_fair_share() {
        let old: Vec<Message> = (0..30).map(|_| turn(Role::User, 60)).collect();
        let before = bodies(&old);
        let after = box_oversize(old, 1200);

        assert_eq!(
            bodies(&after),
            before,
            "a transcript over the room with nothing over its share is left as written"
        );
    }

    #[test]
    fn a_multibyte_turn_is_never_cut_mid_character() {
        let body = "漢字テスト".repeat(600);
        let boxed = box_body(&body, 200);

        assert!(boxed.starts_with('漢'));
        assert!(boxed.ends_with('ト'));
        assert!(
            !boxed.chars().any(|c| c == '\u{fffd}'),
            "slicing on character boundaries cannot corrupt the text"
        );
    }

    #[test]
    fn the_recap_room_pays_for_the_answer_and_the_instruction() {
        let framing =
            estimate_text_tokens(RECAP_INSTRUCTION) + estimate_text_tokens(RECAP_MERGE_NOTE);
        assert_eq!(recap_room(4096, 1024), 4096 - 1024 - framing);
        assert_eq!(
            recap_room(2000, 2048),
            0,
            "a window smaller than the recap's own ask has no room for a transcript"
        );
    }

    #[test]
    fn an_impossible_room_boxes_to_the_floor_rather_than_to_nothing() {
        let old = vec![turn(Role::User, 100), turn(Role::Agent, 100)];
        let after = box_oversize(old, 8);

        assert!(after.iter().all(|m| omitted(&m.content).is_some()));
        assert!(
            estimate_tokens(&after) <= 2 * (MIN_BOX_ALLOWANCE + 4),
            "the floor on a turn's allowance outranks a room no transcript could fit"
        );
    }

    #[test]
    fn decoder_emits_a_delta_from_a_complete_event() {
        let event = format!("data: {}\n\n", chunk("Hello"));
        assert_eq!(deltas(event.as_bytes()), vec!["Hello".to_string()]);
    }

    #[test]
    fn decoder_buffers_a_chunk_split_mid_line() {
        let event = format!("data: {}\n\n", chunk("Hel"));
        let bytes = event.as_bytes();
        let (head, tail) = bytes.split_at(10);

        let mut decoder = SseDecoder::new();
        let mut out = decoder.push(head);
        assert!(out.is_empty(), "no complete line yet");
        out.extend(decoder.push(tail));

        assert_eq!(texts(out), vec!["Hel".to_string()]);
    }

    #[test]
    fn decoder_handles_multiple_events_in_one_chunk() {
        let events = format!("data: {}\n\ndata: {}\n\n", chunk("a"), chunk("b"));
        assert_eq!(
            deltas(events.as_bytes()),
            vec!["a".to_string(), "b".to_string()]
        );
    }

    #[test]
    fn decoder_terminates_on_done_and_ignores_later_data() {
        let mut decoder = SseDecoder::new();
        let first = decoder.push(b"data: [DONE]\n\n");
        assert!(first.is_empty());
        // After [DONE] the decoder is finished and drops any further input.
        let later = decoder.push(format!("data: {}\n\n", chunk("ignored")).as_bytes());
        assert!(later.is_empty());
    }

    #[test]
    fn decoder_skips_keep_alive_comments() {
        assert!(decode(b": keep-alive\n\n").is_empty());
    }

    #[test]
    fn decoder_skips_null_or_missing_content() {
        let role_only =
            br#"data: {"choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}"#;
        assert!(decode(role_only).is_empty());

        let null_content =
            br#"data: {"choices":[{"index":0,"delta":{"content":null},"finish_reason":"stop"}]}"#;
        assert!(decode(null_content).is_empty());
    }

    #[test]
    fn decoder_handles_crlf_line_endings() {
        let event = format!("data: {}\r\n\r\n", chunk("x"));
        assert_eq!(deltas(event.as_bytes()), vec!["x".to_string()]);
    }

    #[test]
    fn decoder_reports_malformed_chunk_json_as_response_error() {
        let items = decode(b"data: {not json}\n\n");
        assert_eq!(items.len(), 1);
        assert!(matches!(items[0], Err(AgentError::Response(_))));
    }

    #[test]
    fn decoder_yields_usage_from_the_trailing_include_usage_chunk() {
        let event = r#"data: {"id":"chatcmpl-1","choices":[],"usage":{"prompt_tokens":31,"completion_tokens":12,"total_tokens":43,"prompt_tokens_details":{"cached_tokens":24}}}"#;
        let items = decode(format!("{event}\n\n").as_bytes());

        assert_eq!(items.len(), 1, "an empty-choices chunk must not error");
        assert!(matches!(
            items[0],
            Ok(AgentChunk::Usage(Usage {
                prompt_tokens: 31,
                completion_tokens: 12,
                total_tokens: 43,
                prompt_tokens_details: Some(PromptCache { cached_tokens: 24 }),
            }))
        ));
    }

    #[test]
    fn decoder_reads_a_null_prompt_cache_detail_as_none() {
        let event = r#"data: {"choices":[],"usage":{"prompt_tokens":31,"completion_tokens":12,"total_tokens":43,"prompt_tokens_details":null}}"#;
        let items = decode(format!("{event}\n\n").as_bytes());

        assert_eq!(items.len(), 1);
        assert!(matches!(
            items[0],
            Ok(AgentChunk::Usage(Usage {
                prompt_tokens_details: None,
                ..
            }))
        ));
    }

    #[test]
    fn decoder_accepts_a_partial_usage_object() {
        let event = r#"data: {"choices":[],"usage":{"total_tokens":43}}"#;
        let items = decode(format!("{event}\n\n").as_bytes());

        assert_eq!(items.len(), 1);
        assert!(matches!(
            items[0],
            Ok(AgentChunk::Usage(Usage {
                prompt_tokens: 0,
                completion_tokens: 0,
                total_tokens: 43,
                prompt_tokens_details: None,
            }))
        ));
    }

    #[test]
    fn wire_message_maps_the_user_role() {
        let message = Message {
            parts: Vec::new(),
            role: Role::User,
            content: "x".to_string(),
        };
        assert_eq!(WireMessage::from(message).role, "user");
    }

    #[test]
    fn wire_message_maps_the_system_role() {
        let message = Message {
            parts: Vec::new(),
            role: Role::System,
            content: "x".to_string(),
        };
        assert_eq!(WireMessage::from(message).role, "system");
    }

    #[test]
    fn decoder_ignores_an_empty_data_line() {
        assert!(decode(b"data:\n\n").is_empty());
        assert!(decode(b"data:   \n\n").is_empty());
        assert!(decode(b"data\n\n").is_empty(), "a field with no colon");
    }

    #[test]
    fn decoder_ignores_non_data_fields() {
        assert!(decode(b"event: message\nid: 7\nretry: 100\n\n").is_empty());
    }

    #[test]
    fn decoder_reports_invalid_utf8_in_a_data_line() {
        let items = decode(b"data: \xff\xfe\n\n");

        assert_eq!(items.len(), 1);
        assert!(matches!(items[0], Err(AgentError::Response(_))));
    }

    #[test]
    fn decoder_preserves_delta_usage_finish_and_multiline_events() {
        // Comments and SSE metadata are ignored; two data fields form one JSON event.
        // Unknown JSON fields are ignored too, while delta, usage, and finish all survive.
        let event = r#": keep-alive
event: message
id: 7
retry: 100
data: {"choices":[{"delta":{"content":"hi"},
data: "finish_reason":"length"}],"usage":{"prompt_tokens":5,"completion_tokens":1,"total_tokens":6},"unknown":"ignored"}

"#;
        let mut decoder = SseDecoder::new();
        let mut items = Vec::new();
        for byte in event.as_bytes() {
            items.extend(decoder.push(&[*byte]));
        }
        assert_eq!(items.len(), 3, "one event yields three items: {items:?}");
        assert!(matches!(&items[0], Ok(AgentChunk::Delta(text)) if text == "hi"));
        assert!(matches!(&items[1], Ok(AgentChunk::Usage(usage)) if usage.total_tokens == 6));
        assert!(matches!(
            &items[2],
            Ok(AgentChunk::Finish(FinishReason::Length))
        ));

        // Null content is tolerated, content_filter is preserved, and EOF without
        // [DONE] dispatches the pending event instead of dropping it.
        let eof_event =
            r#"data: {"choices":[{"delta":{"content":null},"finish_reason":"content_filter"}]}"#;
        let mut eof = SseDecoder::new();
        assert!(eof.push(eof_event.as_bytes()).is_empty());
        let items = eof.finish();
        assert_eq!(items.len(), 1);
        assert!(matches!(
            &items[0],
            Ok(AgentChunk::Finish(FinishReason::ContentFilter))
        ));
        assert!(eof.is_finished());
        assert!(eof.push(b"data: [DONE]\n\n").is_empty());

        // An explicit marker still stops immediately and ignores later input.
        let mut done = SseDecoder::new();
        assert!(done.push(b"data: [DONE]\n\n").is_empty());
        assert!(done.is_finished());
        assert!(done.push(b"data: {not json}\n\n").is_empty());
    }

    #[test]
    fn decoder_reassembles_a_multibyte_character_split_across_chunks() {
        let event = format!("data: {}\n\n", chunk("héllo"));
        let mut decoder = SseDecoder::new();
        let mut out = Vec::new();
        for byte in event.as_bytes() {
            out.extend(decoder.push(&[*byte]));
        }

        assert_eq!(texts(out), vec!["héllo".to_string()]);
    }

    fn english_echo() -> EchoAgent {
        EchoAgent {
            recap: EN_US.placeholder_summary,
        }
    }

    #[test]
    fn echo_agent_echoes_the_most_recent_user_turn() {
        let history = vec![
            Message {
                parts: Vec::new(),
                role: Role::User,
                content: "first".to_string(),
            },
            Message {
                parts: Vec::new(),
                role: Role::Agent,
                content: "reply".to_string(),
            },
            Message {
                parts: Vec::new(),
                role: Role::User,
                content: "second".to_string(),
            },
        ];
        let items = block_on(english_echo().send(history).collect::<Vec<_>>());

        assert_eq!(items.len(), 1);
        assert!(matches!(&items[0], Ok(AgentChunk::Delta(text)) if text == "echo: second"));
    }

    #[test]
    fn echo_agent_without_a_user_turn_answers_an_empty_echo() {
        let history = vec![Message {
            parts: Vec::new(),
            role: Role::System,
            content: "notice".to_string(),
        }];
        let items = block_on(english_echo().send(history).collect::<Vec<_>>());

        assert_eq!(items.len(), 1);
        assert!(matches!(&items[0], Ok(AgentChunk::Delta(text)) if text == "echo: "));
    }

    #[test]
    fn echo_agent_summarizes_with_the_placeholder() {
        let (summary, usage) = block_on(english_echo().summarize(Vec::new(), 128, None))
            .result
            .expect("the placeholder always succeeds");

        assert_eq!(
            summary, "(earlier messages were dropped to fit the context limit)",
            "the English table's bytes, unchanged"
        );
        assert_eq!(usage, None);
    }

    use crate::config::Config;
    use crate::lang::{EN_US, ES_MX, Lang};

    #[test]
    fn a_base_url_loses_whitespace_and_trailing_slashes() {
        assert_eq!(
            normalized_base_url("  http://localhost:9931/v1/  "),
            "http://localhost:9931/v1"
        );
        assert_eq!(
            normalized_base_url("http://localhost:9931/v1///"),
            "http://localhost:9931/v1"
        );
        assert_eq!(
            normalized_base_url("http://localhost:9931"),
            "http://localhost:9931"
        );
        assert_eq!(normalized_base_url("   "), "");
    }

    #[test]
    fn the_agent_normalizes_a_pasted_base_url() {
        let agent = OpenAiAgent::new(
            &Config {
                base_url: "http://localhost:9931/v1/".to_string(),
                ..Config::default()
            },
            None,
            None,
            None,
        )
        .expect("a client builds");

        assert_eq!(agent.base_url, "http://localhost:9931/v1");
    }

    /// A llama.cpp-style listing: one model, its id a path, the window beside it.
    const LLAMA_LISTING: &str = r#"{"object":"list","data":[{"id":"/models/qwen3.gguf","object":"model","owned_by":"llamacpp","context_length":260000,"max_context_length":260000}]}"#;

    #[test]
    fn a_lone_entry_reports_its_window_though_its_id_is_a_path() {
        assert_eq!(
            listing_window(LLAMA_LISTING, "Local").unwrap(),
            Some(260_000)
        );
    }

    #[test]
    fn the_entry_matching_the_model_in_use_is_the_one_read() {
        let body = r#"{"data":[{"id":"other","context_length":4096},{"id":"Local","context_length":8192}]}"#;
        assert_eq!(listing_window(body, "Local").unwrap(), Some(8192));
    }

    #[test]
    fn several_models_none_of_them_the_one_in_use_says_nothing() {
        let body = r#"{"data":[{"id":"other","context_length":4096},{"id":"second","context_length":8192}]}"#;
        assert_eq!(listing_window(body, "Local").unwrap(), None);
    }

    #[test]
    fn a_started_window_outranks_a_larger_ceiling_beside_it() {
        let body = r#"{"data":[{"id":"Local","max_context_length":32768,"max_model_len":4096}]}"#;
        assert_eq!(
            listing_window(body, "Local").unwrap(),
            Some(4096),
            "what the server serves today, not the biggest number it names"
        );
    }

    #[test]
    fn an_older_listing_reports_the_window_inside_its_meta() {
        let body = r#"{"data":[{"id":"Local","meta":{"n_ctx":2048,"n_ctx_train":8192}}]}"#;
        assert_eq!(
            listing_window(body, "Local").unwrap(),
            Some(2048),
            "the loaded window, not the trained one"
        );
    }

    #[test]
    fn a_listing_naming_no_window_reports_none() {
        let body = r#"{"data":[{"id":"Local","object":"model","owned_by":"ollama"}]}"#;
        assert_eq!(listing_window(body, "Local").unwrap(), None);
    }

    #[test]
    fn unsafe_context_budgets_are_safe() {
        let entry = ModelWindowEntry {
            id: "Local".to_string(),
            context_length: Some(0),
            max_model_len: Some(0),
            max_context_length: Some(4096),
            meta: Some(ModelMeta { n_ctx: Some(8192) }),
        };
        assert_eq!(
            reported_window(&entry),
            Some(4096),
            "zero fields fall through individually"
        );

        let body = r#"{"data":[{"id":"Local","context_length":0,"max_model_len":0,"max_context_length":0,"meta":{"n_ctx":0}}]}"#;
        assert_eq!(
            listing_window(body, "Local").expect("the listing parses"),
            None,
            "an all-zero listing is unknown, not a zero-token window"
        );
    }

    #[test]
    fn a_body_that_is_not_a_listing_is_a_bad_response() {
        assert!(matches!(
            listing_window("<html>not json</html>", "Local"),
            Err(AgentError::Response(_))
        ));
    }

    fn http(body: &str) -> AgentError {
        AgentError::Http {
            status: 400,
            body: body.to_string(),
        }
    }

    #[test]
    fn each_servers_words_about_the_context_window_are_recognized() {
        // Bodies quoted from the servers' own emitters.
        let llama = r#"{"error":{"code":400,"message":"request (4390 tokens) exceeds the available context size (4096 tokens), try increasing it","type":"exceed_context_size_error","n_prompt_tokens":4390,"n_ctx":4096}}"#;
        let openai = r#"{"error":{"message":"This model's maximum context length is 4096 tokens. However, you requested 4269 tokens.","type":"invalid_request_error","param":"messages","code":"context_length_exceeded"}}"#;
        let ollama = r#"{"error":"the prompt is longer than the context length currently available to the model; shorten the prompt"}"#;
        let studio = r#"{"error":"The number of tokens to keep from the initial prompt is greater than the context length (n_keep: 13055>= n_ctx: 4096)."}"#;
        let vllm = r#"{"error":{"message":"Input length (5120) exceeds model's maximum context length (4096).","type":"BadRequestError","param":null,"code":400}}"#;

        for body in [llama, openai, ollama, studio, vllm] {
            assert!(http(body).is_over_length(), "not recognized: {body}");
        }
    }

    #[test]
    fn a_refusal_about_something_else_is_not_read_as_over_length() {
        let refused = http(
            r#"{"error":{"message":"unknown field: stream_options","type":"invalid_request_error"}}"#,
        );
        assert!(!refused.is_over_length());
        let parsed = AgentError::Response("no completion choices in response".to_string());
        assert!(!parsed.is_over_length());
    }

    #[test]
    fn the_http_status_of_a_failed_request_is_readable() {
        assert_eq!(http("{}").http_status(), Some(400));
        assert_eq!(
            AgentError::EmptySummary.http_status(),
            None,
            "a failure with no response has no status"
        );
    }

    /// The wire roles and contents a history maps to, for comparing a whole
    /// `wire_messages` result at once.
    fn wired(messages: &[WireMessage]) -> Vec<(&str, &str)> {
        messages
            .iter()
            .map(|message| (message.role.as_str(), message.content.as_str()))
            .collect()
    }

    #[test]
    fn a_persona_leads_the_request_as_one_system_message() {
        let agent = OpenAiAgent::new(&Config::default(), Some("You are X."), None, None)
            .expect("a client builds");
        let history = vec![
            Message {
                parts: Vec::new(),
                role: Role::User,
                content: "hi".to_string(),
            },
            Message {
                parts: Vec::new(),
                role: Role::Agent,
                content: "hello".to_string(),
            },
        ];

        let messages = agent.wire_messages(history);

        assert_eq!(
            wired(&messages),
            vec![
                ("system", "You are X."),
                ("user", "hi"),
                ("assistant", "hello"),
            ],
            "the persona leads, the history keeps its order"
        );
    }

    #[test]
    fn no_persona_sends_no_system_message() {
        let agent =
            OpenAiAgent::new(&Config::default(), None, None, None).expect("a client builds");
        let history = vec![
            Message {
                parts: Vec::new(),
                role: Role::User,
                content: "hi".to_string(),
            },
            Message {
                parts: Vec::new(),
                role: Role::Agent,
                content: "hello".to_string(),
            },
        ];

        assert_eq!(
            wired(&agent.wire_messages(history)),
            vec![("user", "hi"), ("assistant", "hello")]
        );
    }

    #[test]
    fn the_persona_is_prepended_once_beside_a_system_notice() {
        let agent = OpenAiAgent::new(&Config::default(), Some("You are X."), None, None)
            .expect("a client builds");
        // App::history() filters notices out, but send() is not required to: the
        // notice rides along, and the persona still leads and appears once.
        let history = vec![
            Message {
                parts: Vec::new(),
                role: Role::System,
                content: "a notice".to_string(),
            },
            Message {
                parts: Vec::new(),
                role: Role::User,
                content: "hi".to_string(),
            },
        ];

        let messages = agent.wire_messages(history);

        assert_eq!(messages[0].content, "You are X.");
        assert_eq!(
            messages
                .iter()
                .filter(|m| m.content == "You are X.")
                .count(),
            1,
            "exactly one persona message"
        );
        assert_eq!(
            wired(&messages),
            vec![
                ("system", "You are X."),
                ("system", "a notice"),
                ("user", "hi"),
            ]
        );
    }

    #[test]
    fn the_reply_language_note_rides_the_leading_system_message() {
        let history = vec![Message {
            parts: Vec::new(),
            role: Role::User,
            content: "hola".to_string(),
        }];
        let note = ES_MX.reply_language_note.expect("Spanish carries a note");

        let spanish = OpenAiAgent::new(
            &Config {
                language: Lang::EsMx,
                ..Config::default()
            },
            Some("You are X."),
            None,
            None,
        )
        .expect("a client builds");
        assert_eq!(
            wired(&spanish.wire_messages(history.clone())),
            vec![
                ("system", &format!("You are X.\n{note}")[..]),
                ("user", "hola"),
            ],
            "the note follows the persona on its own line"
        );

        let english = OpenAiAgent::new(&Config::default(), Some("You are X."), None, None)
            .expect("a client builds");
        assert_eq!(
            wired(&english.wire_messages(history)),
            vec![("system", "You are X."), ("user", "hola")],
            "English sends the persona alone"
        );
    }

    #[test]
    fn a_note_without_a_persona_leads_as_its_own_system_message() {
        let history = vec![Message {
            parts: Vec::new(),
            role: Role::User,
            content: "hola".to_string(),
        }];
        let agent = OpenAiAgent::new(
            &Config {
                language: Lang::EsMx,
                ..Config::default()
            },
            None,
            None,
            None,
        )
        .expect("a client builds");
        let note = ES_MX.reply_language_note.expect("Spanish carries a note");

        assert_eq!(
            wired(&agent.wire_messages(history)),
            vec![("system", note), ("user", "hola")]
        );
    }

    /// The number of `system` turns in a request: the one thing this feature must never
    /// grow, so every composition test counts it rather than trusting a first index.
    fn system_count(messages: &[WireMessage]) -> usize {
        messages.iter().filter(|m| m.role == "system").count()
    }

    #[test]
    fn the_post_history_closes_the_one_system_message_after_the_persona() {
        let agent = OpenAiAgent::new(
            &Config::default(),
            Some("You are X."),
            Some("Keep it short."),
            None,
        )
        .expect("a client builds");
        let history = vec![
            Message {
                parts: Vec::new(),
                role: Role::User,
                content: "hi".to_string(),
            },
            Message {
                parts: Vec::new(),
                role: Role::Agent,
                content: "hello".to_string(),
            },
        ];

        let messages = agent.wire_messages(history);

        assert_eq!(
            system_count(&messages),
            1,
            "the post-history joins the persona's message rather than adding a second"
        );
        assert_eq!(
            wired(&messages),
            vec![
                ("system", "You are X.\nKeep it short."),
                ("user", "hi"),
                ("assistant", "hello"),
            ],
            "the post-history closes the system message and the history keeps its order"
        );
    }

    #[test]
    fn the_post_history_follows_the_reply_language_note() {
        let note = ES_MX.reply_language_note.expect("Spanish carries a note");
        let agent = OpenAiAgent::new(
            &Config {
                language: Lang::EsMx,
                ..Config::default()
            },
            Some("You are X."),
            Some("Keep it short."),
            None,
        )
        .expect("a client builds");
        let history = vec![Message {
            parts: Vec::new(),
            role: Role::User,
            content: "hola".to_string(),
        }];

        let messages = agent.wire_messages(history);

        assert_eq!(system_count(&messages), 1);
        assert_eq!(
            wired(&messages),
            vec![
                ("system", &format!("You are X.\n{note}\nKeep it short.")[..]),
                ("user", "hola"),
            ],
            "the note keeps its line and the post-history closes the message"
        );
    }

    #[test]
    fn the_about_user_block_follows_the_persona_and_precedes_the_note() {
        let note = ES_MX.reply_language_note.expect("Spanish carries a note");
        let heading = ES_MX.about_user_heading;
        let agent = OpenAiAgent::new(
            &Config {
                language: Lang::EsMx,
                ..Config::default()
            },
            Some("You are X."),
            Some("Keep it short."),
            Some("Writes Rust; dislikes long replies."),
        )
        .expect("a client builds");
        let history = vec![Message {
            parts: Vec::new(),
            role: Role::User,
            content: "hola".to_string(),
        }];

        let messages = agent.wire_messages(history);

        assert_eq!(
            system_count(&messages),
            1,
            "the profile joins the one system message, it never adds a second"
        );
        assert_eq!(
            wired(&messages),
            vec![
                (
                    "system",
                    &format!(
                        "You are X.\n{heading}: Writes Rust; dislikes long replies.\n{note}\nKeep it short."
                    )[..]
                ),
                ("user", "hola"),
            ],
            "the persona leads, the profile names the user, the note answers, and the card closes"
        );
    }

    #[test]
    fn an_absent_or_blank_profile_adds_no_heading_at_all() {
        let history = || {
            vec![Message {
                parts: Vec::new(),
                role: Role::User,
                content: "hi".to_string(),
            }]
        };

        for absent in [None, Some(""), Some("  \n\t ")] {
            let agent = OpenAiAgent::new(&Config::default(), Some("You are X."), None, absent)
                .expect("a client builds");
            assert_eq!(
                wired(&agent.wire_messages(history())),
                vec![("system", "You are X."), ("user", "hi")],
                "a Me card describing nothing must not leave its heading standing alone: {absent:?}"
            );
        }
    }

    #[test]
    fn a_blank_post_history_leaves_the_system_message_as_it_was() {
        let history = || {
            vec![Message {
                parts: Vec::new(),
                role: Role::User,
                content: "hi".to_string(),
            }]
        };
        let note = ES_MX.reply_language_note.expect("Spanish carries a note");

        for blank in [None, Some(""), Some("  \n\t ")] {
            let english = OpenAiAgent::new(&Config::default(), Some("You are X."), blank, None)
                .expect("a client builds");
            let english_messages = english.wire_messages(history());
            assert_eq!(system_count(&english_messages), 1);
            assert_eq!(
                wired(&english_messages),
                vec![("system", "You are X."), ("user", "hi")],
                "blank post-history {blank:?} adds no trailing newline and no empty line"
            );

            let spanish = OpenAiAgent::new(
                &Config {
                    language: Lang::EsMx,
                    ..Config::default()
                },
                Some("You are X."),
                blank,
                None,
            )
            .expect("a client builds");
            let spanish_messages = spanish.wire_messages(history());
            assert_eq!(system_count(&spanish_messages), 1);
            assert_eq!(
                wired(&spanish_messages),
                vec![
                    ("system", &format!("You are X.\n{note}")[..]),
                    ("user", "hi")
                ],
                "the note keeps its line and the message ends there for {blank:?}"
            );
        }
    }

    #[test]
    fn a_recap_carries_the_transcript_and_never_the_post_history() {
        let old = vec![
            Message {
                parts: Vec::new(),
                role: Role::User,
                content: "hi".to_string(),
            },
            Message {
                parts: Vec::new(),
                role: Role::Agent,
                content: "hello".to_string(),
            },
        ];

        let messages = OpenAiAgent::recap_messages(old);

        assert_eq!(
            system_count(&messages),
            0,
            "a recap is the transcript plus one trailing instruction, with no system turn"
        );
        assert_eq!(
            wired(&messages),
            vec![
                ("user", "hi"),
                ("assistant", "hello"),
                ("user", RECAP_INSTRUCTION),
            ]
        );
        // The isolation is structural rather than asserted: recap_messages takes only the
        // transcript, so no persona or post-history has a path into a recap request.
    }

    #[test]
    fn the_placeholder_note_and_recap_come_from_the_language_table() {
        let spanish = Config {
            base_url: String::new(),
            language: Lang::EsMx,
            ..Config::default()
        };
        let (agent, note) =
            build_agent(&spanish, None, None, None).expect("the placeholder needs no HTTP client");
        assert_eq!(note.expect("a startup note"), ES_MX.placeholder_note);

        let (recap, usage) = block_on(agent.summarize(Vec::new(), 128, None))
            .result
            .expect("the placeholder always succeeds");
        assert_eq!(recap, ES_MX.placeholder_summary);
        assert_eq!(usage, None);

        let english = Config {
            base_url: String::new(),
            ..Config::default()
        };
        let (agent, note) =
            build_agent(&english, None, None, None).expect("the placeholder needs no HTTP client");
        assert_eq!(note.expect("a startup note"), EN_US.placeholder_note);

        let (recap, _) = block_on(agent.summarize(Vec::new(), 128, None))
            .result
            .expect("the placeholder always succeeds");
        assert_eq!(recap, EN_US.placeholder_summary);
    }

    #[test]
    fn finish_flushes_a_final_line_without_a_newline() {
        let event = format!("data: {}", chunk("tail"));
        let mut decoder = SseDecoder::new();
        assert!(decoder.push(event.as_bytes()).is_empty(), "no newline yet");

        assert_eq!(texts(decoder.finish()), vec!["tail".to_string()]);
        assert!(decoder.is_finished());
        assert!(
            decoder.finish().is_empty(),
            "a finished decoder holds nothing"
        );
    }

    #[test]
    fn finish_is_empty_when_the_body_ended_between_events() {
        let event = format!("data: {}\n\n", chunk("done"));
        let mut decoder = SseDecoder::new();
        assert_eq!(
            texts(decoder.push(event.as_bytes())),
            vec!["done".to_string()]
        );

        assert!(decoder.finish().is_empty());
    }

    #[test]
    fn finish_reports_invalid_json_in_the_tail_line() {
        let mut decoder = SseDecoder::new();
        assert!(decoder.push(b"data: {not json}").is_empty());

        let items = decoder.finish();
        assert!(matches!(items.as_slice(), [Err(AgentError::Response(_))]));
    }

    #[test]
    fn decoder_reports_finished_after_done() {
        let mut decoder = SseDecoder::new();
        assert!(!decoder.is_finished());

        let _ = decoder.push(b"data: [DONE]\n\n");
        assert!(decoder.is_finished());
    }

    #[test]
    fn feed_stops_on_done_and_flushes_an_unterminated_tail() {
        let done = format!("data: {}\ndata: [DONE]\n", chunk("last"));
        let mut decoder = SseDecoder::new();
        let (items, stop) = feed(&mut decoder, Some(done.as_bytes()));
        assert_eq!(texts(items), vec!["last".to_string()]);
        assert!(stop, "a chunk carrying [DONE] stops the source");

        let mut decoder = SseDecoder::new();
        let pending = format!("data: {}", chunk("tail"));
        let (items, stop) = feed(&mut decoder, Some(pending.as_bytes()));
        assert!(items.is_empty());
        assert!(!stop);

        let (items, stop) = feed(&mut decoder, None);
        assert_eq!(texts(items), vec!["tail".to_string()]);
        assert!(stop, "the end of the body stops the source");
    }

    #[test]
    fn a_recap_cut_at_its_cap_is_refused_like_a_blank_one() {
        let recap = "## Scene or Objective\n- a harbor\n## Cast or Files\n- User, Assistant";
        let at_cap = Usage {
            prompt_tokens: 900,
            completion_tokens: 1024,
            total_tokens: 1924,
            prompt_tokens_details: None,
        };
        let under_cap = Usage {
            prompt_tokens: 900,
            completion_tokens: 396,
            total_tokens: 1296,
            prompt_tokens_details: None,
        };

        assert!(recap_usable(
            recap,
            1024,
            Some(under_cap),
            Some(&FinishReason::Stop)
        ));
        assert!(
            !recap_usable(recap, 1024, Some(at_cap), Some(&FinishReason::Stop)),
            "a completion that spent the whole cap stopped mid-section"
        );
        assert!(
            !recap_usable("   ", 1024, Some(under_cap), Some(&FinishReason::Stop)),
            "a blank is no recap"
        );
        assert!(
            recap_usable(recap, 1024, None, None),
            "no finish reason and no usage leaves only the blank check"
        );
        assert!(
            recap_usable(recap, 1024, None, Some(&FinishReason::ContentFilter)),
            "other finish reasons retain the blank and usage rules"
        );
    }

    #[test]
    fn only_the_recap_request_asks_the_endpoint_not_to_reason() {
        let agent = OpenAiAgent::new(&Config::default(), Some("You are X."), None, None)
            .expect("a client builds");
        let turns = [WireMessage {
            role: "user".to_string(),
            content: "hi".to_string(),
        }];
        let built = |no_reasoning: bool| {
            agent
                .post(
                    &turns,
                    RequestOptions {
                        stream: false,
                        include_usage: false,
                        no_reasoning,
                        max_tokens: Some(1024),
                    },
                )
                .expect("a request builds")
                .build()
                .expect("a request")
        };
        let body = |request: &reqwest::Request| -> serde_json::Value {
            let bytes = request
                .body()
                .and_then(reqwest::Body::as_bytes)
                .expect("a JSON body");
            serde_json::from_slice(bytes).expect("the body is JSON")
        };

        assert!(
            body(&built(false)).get("reasoning_effort").is_none(),
            "a reply keeps the endpoint's thinking: it is part of how it is written"
        );
        assert_eq!(
            body(&built(true))["reasoning_effort"],
            serde_json::json!("none"),
            "the recap is the re-reading task, so it asks for none"
        );
    }

    #[test]
    fn a_request_body_carries_only_the_optional_fields_it_sets() {
        let turns = [WireMessage {
            role: "user".to_string(),
            content: "hi".to_string(),
        }];
        let streaming = ChatRequest {
            model: "m",
            messages: &turns,
            stream: true,
            stream_options: Some(StreamOptions {
                include_usage: true,
            }),
            reasoning_effort: Some("none"),
            max_tokens: Some(128),
        };
        let value = serde_json::to_value(&streaming).expect("a request serializes");
        assert_eq!(value["stream"], serde_json::json!(true));
        assert_eq!(
            value["stream_options"]["include_usage"],
            serde_json::json!(true)
        );
        assert_eq!(value["reasoning_effort"], serde_json::json!("none"));
        assert_eq!(value["max_tokens"], serde_json::json!(128));

        let plain = ChatRequest {
            model: "m",
            messages: &[],
            stream: false,
            stream_options: None,
            reasoning_effort: None,
            max_tokens: None,
        };
        let value = serde_json::to_value(&plain).expect("a request serializes");
        assert!(value.get("stream").is_none());
        assert!(value.get("stream_options").is_none());
        assert!(value.get("reasoning_effort").is_none());
        assert!(value.get("max_tokens").is_none());
    }

    /// One canned HTTP response for the loopback stub transport.
    struct StubResponse<B = &'static str> {
        status: u16,
        headers: Vec<(&'static str, &'static str)>,
        body: B,
    }

    /// A loopback HTTP stub serving `responses` in order, one connection each, and
    /// returning the request bodies it saw. It runs on an OS thread and uses
    /// `Retry-After: 0` in tests, so no fixed sleep or network endpoint is needed.
    fn stub_server<B: AsRef<str> + Send + 'static>(
        responses: Vec<StubResponse<B>>,
    ) -> (String, std::thread::JoinHandle<Vec<String>>) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let address = listener.local_addr().expect("a local address");
        listener
            .set_nonblocking(true)
            .expect("a nonblocking listener");
        let handle = std::thread::spawn(move || {
            let deadline = std::time::Instant::now() + Duration::from_secs(5);
            let mut requests = Vec::new();
            for response in responses {
                let mut stream = loop {
                    match listener.accept() {
                        Ok((stream, _)) => break stream,
                        Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                            assert!(
                                std::time::Instant::now() < deadline,
                                "stub server timed out waiting for a request"
                            );
                            std::thread::yield_now();
                        }
                        Err(error) => panic!("stub accept failed: {error}"),
                    }
                };
                stream
                    .set_read_timeout(Some(Duration::from_secs(5)))
                    .expect("a read timeout");
                let mut raw = Vec::new();
                let mut chunk = [0u8; 4096];
                let header_end = loop {
                    if let Some(position) = raw.windows(4).position(|window| window == b"\r\n\r\n")
                    {
                        break position + 4;
                    }
                    let read = std::io::Read::read(&mut stream, &mut chunk)
                        .expect("stub reads request headers");
                    assert!(read > 0, "request ended before its headers");
                    raw.extend_from_slice(&chunk[..read]);
                };
                let headers = String::from_utf8_lossy(&raw[..header_end]).to_ascii_lowercase();
                let length = headers
                    .lines()
                    .find_map(|line| {
                        line.strip_prefix("content-length:")
                            .and_then(|value| value.trim().parse::<usize>().ok())
                    })
                    .unwrap_or(0);
                while raw.len() < header_end + length {
                    let read = std::io::Read::read(&mut stream, &mut chunk)
                        .expect("stub reads request body");
                    assert!(read > 0, "request ended before its body");
                    raw.extend_from_slice(&chunk[..read]);
                }
                requests.push(
                    String::from_utf8_lossy(&raw[header_end..header_end + length]).into_owned(),
                );
                let body = response.body.as_ref();
                let mut reply = format!(
                    "HTTP/1.1 {} {}\r\nConnection: close\r\nContent-Length: {}\r\n",
                    response.status,
                    if response.status == 200 {
                        "OK"
                    } else {
                        "Error"
                    },
                    body.len()
                );
                for (name, value) in response.headers {
                    reply.push_str(&format!("{name}: {value}\r\n"));
                }
                reply.push_str("\r\n");
                reply.push_str(body);
                std::io::Write::write_all(&mut stream, reply.as_bytes())
                    .expect("stub writes its response");
                std::io::Write::flush(&mut stream).expect("stub flushes its response");
            }
            requests
        });
        (format!("http://{address}/v1"), handle)
    }

    fn stub_agent(base_url: &str, stream: bool, retry_policy: RetryPolicy) -> OpenAiAgent {
        OpenAiAgent::new(
            &Config {
                base_url: base_url.to_string(),
                stream,
                retry_policy,
                ..Config::default()
            },
            None,
            None,
            None,
        )
        .expect("a loopback client builds")
    }

    fn stub_history() -> Vec<Message> {
        vec![Message {
            parts: Vec::new(),
            role: Role::User,
            content: "hi".to_string(),
        }]
    }

    /// GAP-17: the bounded Retry-After policy is decided from the status and headers
    /// alone, sleeps no longer than the 30-second cap, skips every ineligible delay
    /// with a reason, and announces both a scheduled retry and a skip. The timeout
    /// settings it sits beside all default inside the validated bound.
    #[tokio::test]
    async fn timeouts_and_retry_after_are_bounded_and_observable() {
        // The cap the bounded policy will sleep on: 30 seconds, and no more.
        assert_eq!(MAX_RETRY_AFTER_MS, 30_000);

        // The timeout defaults are positive and inside the validated bound.
        let config = Config::default();
        for millis in [
            config.connect_timeout_ms,
            config.read_timeout_ms,
            config.plain_timeout_ms,
        ] {
            assert!(
                millis > 0 && millis <= crate::config::MAX_TIMEOUT_MS,
                "timeout {millis} is inside the bound"
            );
        }

        // An off policy never retries, even a policy-eligible response.
        assert_eq!(
            retry_outcome(429, Some("5"), RetryPolicy::Off),
            RetryOutcome::NoRetry
        );
        // A bounded policy retries a 429/503 whose numeric delay is within the cap.
        assert_eq!(
            retry_outcome(429, Some("5"), RetryPolicy::Bounded),
            RetryOutcome::Retry {
                delay: Duration::from_secs(5)
            }
        );
        assert_eq!(
            retry_outcome(503, Some("30"), RetryPolicy::Bounded),
            RetryOutcome::Retry {
                delay: Duration::from_secs(30)
            }
        );
        // A delay above the cap is skipped, never waited out.
        assert_eq!(
            retry_outcome(429, Some("31"), RetryPolicy::Bounded),
            RetryOutcome::Skip {
                reason: RetrySkip::DelayTooLong
            }
        );
        // The remaining skip reasons: missing, HTTP date, invalid, negative.
        assert_eq!(
            retry_outcome(429, None, RetryPolicy::Bounded),
            RetryOutcome::Skip {
                reason: RetrySkip::Missing
            }
        );
        assert_eq!(
            retry_outcome(
                429,
                Some("Wed, 21 Oct 2015 07:28:00 GMT"),
                RetryPolicy::Bounded
            ),
            RetryOutcome::Skip {
                reason: RetrySkip::HttpDate
            }
        );
        assert_eq!(
            retry_outcome(429, Some("soon"), RetryPolicy::Bounded),
            RetryOutcome::Skip {
                reason: RetrySkip::Invalid
            }
        );
        assert_eq!(
            retry_outcome(429, Some("-1"), RetryPolicy::Bounded),
            RetryOutcome::Skip {
                reason: RetrySkip::Negative
            }
        );
        // A status outside 429/503 is never retried, whatever the header says.
        assert_eq!(
            retry_outcome(400, Some("5"), RetryPolicy::Bounded),
            RetryOutcome::NoRetry
        );
        assert_eq!(
            retry_outcome(200, Some("5"), RetryPolicy::Bounded),
            RetryOutcome::NoRetry
        );

        // Observability: a scheduled retry names its delay, a skip names its reason,
        // and a non-eligible response announces nothing.
        let scheduled = retry_notice(
            &RetryOutcome::Retry {
                delay: Duration::from_secs(5),
            },
            &lang::EN_US,
        )
        .expect("a scheduled retry is observable");
        assert!(
            scheduled.contains("5000"),
            "the notice names the delay: {scheduled}"
        );
        let skipped = retry_notice(
            &RetryOutcome::Skip {
                reason: RetrySkip::Missing,
            },
            &lang::EN_US,
        )
        .expect("a skipped retry is observable");
        assert!(
            skipped.contains("missing Retry-After"),
            "the notice names the reason: {skipped}"
        );
        let spanish_skip = retry_notice(
            &RetryOutcome::Skip {
                reason: RetrySkip::Missing,
            },
            &lang::ES_MX,
        )
        .expect("a localized skipped retry is observable");
        assert!(
            spanish_skip.contains("falta Retry-After") && !spanish_skip.contains("missing"),
            "the skip reason is translated: {spanish_skip}"
        );
        assert!(retry_notice(&RetryOutcome::NoRetry, &lang::EN_US).is_none());

        // A synthetic loopback transport, with Retry-After: 0 so no fixed sleep is
        // needed: a streaming 429 schedules one retry, emits the notice chunk, and
        // decodes the retried body.
        let sse = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
        let (url, server) = stub_server(vec![
            StubResponse {
                status: 429,
                headers: vec![("Retry-After", "0")],
                body: "busy",
            },
            StubResponse {
                status: 200,
                headers: vec![("Content-Type", "text/event-stream")],
                body: sse,
            },
        ]);
        let agent = stub_agent(&url, true, RetryPolicy::Bounded);
        let items = agent.send(stub_history()).collect::<Vec<_>>().await;
        assert!(items.iter().any(|item| matches!(
            item,
            Ok(AgentChunk::Retry(RetryOutcome::Retry { delay })) if *delay == Duration::ZERO
        )));
        assert!(items.iter().any(|item| matches!(
            item,
            Ok(AgentChunk::Delta(text)) if text == "ok"
        )));
        assert_eq!(server.join().expect("stub server finishes").len(), 2);

        // A 400 on the first streaming request falls back without stream_options, and
        // a 429 on that fallback still goes through the bounded retry (three requests).
        let sse2 = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok2\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
        let (url, server) = stub_server(vec![
            StubResponse {
                status: 400,
                headers: vec![],
                body: "unknown field",
            },
            StubResponse {
                status: 429,
                headers: vec![("Retry-After", "0")],
                body: "busy",
            },
            StubResponse {
                status: 200,
                headers: vec![("Content-Type", "text/event-stream")],
                body: sse2,
            },
        ]);
        let agent = stub_agent(&url, true, RetryPolicy::Bounded);
        let items = agent.send(stub_history()).collect::<Vec<_>>().await;
        assert!(items.iter().any(|item| matches!(
            item,
            Ok(AgentChunk::Retry(RetryOutcome::Retry { delay })) if *delay == Duration::ZERO
        )));
        assert!(items.iter().any(|item| matches!(
            item,
            Ok(AgentChunk::Delta(text)) if text == "ok2"
        )));
        let requests = server.join().expect("stub server finishes");
        assert_eq!(requests.len(), 3);
        assert!(requests[0].contains("stream_options"));
        assert!(!requests[1].contains("stream_options"));

        // A skipped retry is reported with its reason and makes no second request.
        let (url, server) = stub_server(vec![StubResponse {
            status: 429,
            headers: vec![("Retry-After", "31")],
            body: "busy",
        }]);
        let agent = stub_agent(&url, true, RetryPolicy::Bounded);
        let items = agent.send(stub_history()).collect::<Vec<_>>().await;
        assert!(matches!(
            items.first(),
            Some(Ok(AgentChunk::Retry(RetryOutcome::Skip {
                reason: RetrySkip::DelayTooLong
            })))
        ));
        assert!(
            items
                .iter()
                .any(|item| matches!(item, Err(AgentError::Http { status: 429, .. })))
        );
        assert_eq!(server.join().expect("stub server finishes").len(), 1);

        // A recap request's retry outcome is returned beside its successful recap, so
        // the reply task can announce it instead of swallowing it.
        let completion = r#"{"choices":[{"index":0,"message":{"role":"assistant","content":"recap text"},"finish_reason":"stop"}]}"#;
        let (url, server) = stub_server(vec![
            StubResponse {
                status: 429,
                headers: vec![("Retry-After", "0")],
                body: "busy",
            },
            StubResponse {
                status: 200,
                headers: vec![("Content-Type", "application/json")],
                body: completion,
            },
        ]);
        let agent = stub_agent(&url, false, RetryPolicy::Bounded);
        let outcome = agent.summarize(Vec::new(), 128, None).await;
        assert_eq!(
            outcome.result.expect("the recap succeeds"),
            ("recap text".to_string(), None)
        );
        assert!(outcome.retries.iter().any(|retry| matches!(
            retry,
            RetryOutcome::Retry { delay } if *delay == Duration::ZERO
        )));
        assert_eq!(server.join().expect("stub server finishes").len(), 2);
    }

    #[tokio::test]
    async fn truncated_recap_without_usage_is_rejected() {
        let body = r#"{"choices":[{"message":{"role":"assistant","content":"cut recap"},"finish_reason":"length"}]}"#;
        let (url, server) = stub_server(vec![StubResponse {
            status: 200,
            headers: vec![("Content-Type", "application/json")],
            body,
        }]);
        let agent = stub_agent(&url, false, RetryPolicy::Off);

        let outcome = agent.summarize(Vec::new(), 128, None).await;
        assert!(
            matches!(outcome.result, Err(AgentError::EmptySummary)),
            "a Length finish reason rejects the recap even without usage"
        );
        assert_eq!(server.join().expect("stub server finishes").len(), 1);
    }

    #[test]
    fn parse_completion_keeps_the_finish_reason() {
        let stopped = parse_completion(SAMPLE).expect("sample parses");
        assert_eq!(stopped.finish, Some(FinishReason::Stop));

        let truncated = parse_completion(
            r#"{"choices":[{"message":{"role":"assistant","content":"cut"},"finish_reason":"length"}]}"#,
        )
        .expect("length body parses");
        assert_eq!(truncated.finish, Some(FinishReason::Length));
        assert_eq!(
            parse_completion(
                r#"{"choices":[{"message":{"content":"x"},"finish_reason":"content_filter"}]}"#
            )
            .expect("filter body parses")
            .finish,
            Some(FinishReason::ContentFilter)
        );
    }

    #[tokio::test]
    async fn bounded_remote_response_buffers_http() {
        let body = "x".repeat(MAX_HTTP_BODY_BYTES + 1);
        let (url, server) = stub_server(vec![StubResponse {
            status: 200,
            headers: vec![("Content-Type", "application/json")],
            body,
        }]);
        let agent = stub_agent(&url, false, RetryPolicy::Off);

        let items = agent.send(stub_history()).collect::<Vec<_>>().await;
        assert!(
            items.iter().any(|item| matches!(
                item,
                Err(AgentError::Response(message))
                    if message.contains("HTTP response body exceeds")
            )),
            "an oversize complete body is a visible response error"
        );
        assert_eq!(server.join().expect("stub server finishes").len(), 1);
    }

    #[test]
    fn bounded_remote_response_buffers_sse() {
        let mut line_decoder = SseDecoder::new();
        let items = line_decoder.push(&vec![b'x'; MAX_SSE_LINE_BYTES + 1]);
        assert!(
            items.iter().any(|item| matches!(
                item,
                Err(AgentError::Response(message)) if message.contains("SSE line exceeds")
            )),
            "an unterminated line cannot grow past its ceiling"
        );
        assert!(line_decoder.is_finished());

        // Each data line is exactly at the line ceiling; five of them exceed the
        // event ceiling even though no individual line does.
        let payload = vec![b'x'; MAX_SSE_LINE_BYTES - b"data: ".len()];
        let mut event = Vec::new();
        for _ in 0..5 {
            event.extend_from_slice(b"data: ");
            event.extend_from_slice(&payload);
            event.push(b'\n');
        }
        event.push(b'\n');
        let mut event_decoder = SseDecoder::new();
        let items = event_decoder.push(&event);
        assert!(
            items.iter().any(|item| matches!(
                item,
                Err(AgentError::Response(message)) if message.contains("SSE event exceeds")
            )),
            "accumulated event data is capped before each append"
        );
        assert!(event_decoder.is_finished());
    }

    #[tokio::test]
    async fn a_non_streaming_finish_reason_reaches_the_stream() {
        let body = r#"{"choices":[{"message":{"role":"assistant","content":"cut short"},"finish_reason":"length"}]}"#;
        let (url, server) = stub_server(vec![StubResponse {
            status: 200,
            headers: vec![("Content-Type", "application/json")],
            body,
        }]);
        let agent = stub_agent(&url, false, RetryPolicy::Off);
        let items = agent.send(stub_history()).collect::<Vec<_>>().await;
        assert!(
            items
                .iter()
                .any(|item| matches!(item, Ok(AgentChunk::Finish(FinishReason::Length))))
        );
        assert_eq!(server.join().expect("stub server finishes").len(), 1);
    }
}
