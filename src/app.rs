//! Chat application state: messages, the input buffer, the endpoint settings and
//! their F2 editing screen, the character picker's F3 state, the persona screen's F4
//! scroll position, and request bookkeeping.
//!
//! Kept free of I/O and rendering so every transition can be unit tested: the
//! character directory is a path the event loop scans, never a read this module does.

use std::collections::VecDeque;
use std::mem;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::agent::{AgentError, Usage};
use crate::character::{Character, expand_macros};
use crate::config::{self, Config, ConfigScreen, Direction};
use crate::lang::{self, Texts};

/// Who authored a chat entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    User,
    Agent,
    System,
    /// Compact recap of turns that were dropped to fit the context budget.
    Summary,
}

/// One typed piece of a committed turn alongside its text: reasoning the
/// endpoint exposed, or a tool call it asked for. Data only — the app never
/// executes a tool call nor synthesizes a tool result, and parts never ride a
/// wire request: they are display and session data, so a plain-text turn's
/// serialization is byte for byte what it was before parts existed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Part {
    /// Reasoning text the endpoint exposed beside its answer.
    Reasoning { text: String },
    /// A tool call the endpoint asked for, kept as data: its id, its function
    /// name, and the raw JSON arguments string exactly as the endpoint sent it.
    ToolCall {
        id: String,
        name: String,
        arguments: String,
    },
}

/// A single chat entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Message {
    pub role: Role,
    pub content: String,
    /// Typed non-text data captured from the endpoint's reply — reasoning and
    /// tool calls — in arrival order. Empty for every plain-text turn, which is
    /// also what the wire and the recap see.
    pub parts: Vec<Part>,
}

/// Whether a completed reply is non-empty for finalization and forced-recap commit.
/// Typed reasoning or tool calls count even when the endpoint supplied no text.
#[must_use]
pub fn reply_has_content(content: &str, parts: &[Part]) -> bool {
    !content.trim().is_empty() || !parts.is_empty()
}

/// Outcome of pressing Enter on the input buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Submit {
    Empty,
    Quit,
    /// The input holds a message to send, carried back so the caller can hold it until
    /// its request dispatches. Nothing is recorded here: a queued message must not enter
    /// the history an earlier, still-running request was built from.
    Send(String),
}

/// Which request a message coming back from a reply task belongs to. Its own type so
/// a reply can never be handed a recap's counter, or the reverse.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RequestId(pub u64);

/// Where a turn sits within its request. User and agent turns share an order so
/// the display timeline can keep the question before its answer without confusing
/// two requests with the same text.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum TurnPhase {
    User,
    Agent,
    #[default]
    Other,
}

impl TurnPhase {
    #[must_use]
    pub fn rank(self) -> u8 {
        match self {
            Self::User => 0,
            Self::Agent => 1,
            Self::Other => 2,
        }
    }
}

/// Display ordering metadata kept beside a wire `Message`. The message itself stays
/// the small role/content value used by agents and recap tests.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct MessageMeta {
    pub order: u64,
    pub request: Option<RequestId>,
    pub phase: TurnPhase,
    /// The actor label at commit time. `None` is only a compatibility fallback for
    /// messages inserted by older test fixtures; production commits always capture one.
    pub label: Option<String>,
}

/// Which shape of the history a recap was built from: the count of compactions at
/// the moment its snapshot was taken. A recap from an older generation describes
/// messages that are no longer there.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct RecapGeneration(pub u64);

impl RecapGeneration {
    /// The generation the next compaction produces.
    #[must_use]
    pub(crate) fn bumped(self) -> Self {
        Self(self.0 + 1)
    }
}

/// What an outstanding reply is doing, as the input line reports it. No reasoning
/// channel is decoded, so these phases say only whether any of the reply has arrived.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplyPhase {
    /// Queued or dispatched, with no delta arrived yet.
    Waiting,
    /// At least one delta has landed.
    Streaming,
}

/// An in-flight reply: its request id, the text streamed so far, the moment it was
/// sent, and the moment its first delta arrived. `started` is stamped by the FIRST
/// delta, i.e. the window the live TPS is measured over — request spawn time (queue
/// + prefill) is excluded on purpose.
#[derive(Debug)]
pub struct Reply {
    pub id: RequestId,
    pub text: String,
    /// Stable display order shared with the dispatched user turn.
    pub order: u64,
    /// The prompt this request was sent for, kept so a reply that failed without a
    /// single character can put that turn back where it can be sent again.
    prompt: String,
    /// When the request was dispatched; the fallback clock for a reply whose deltas
    /// arrive in a burst and give no meaningful streamed window.
    begun: Instant,
    started: Option<Instant>,
}

/// The character in play: what the F3 screen committed, the persona prompt its
/// scenario composes, the opening its choice named, and the portrait its card's art
/// reduced to. The prompt never enters the history; the notice that announces a change
/// names the character and scenario instead. The opening is the one part that does
/// enter the history, as the character's own first turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Persona {
    /// The card the choice came from, kept whole so the F4 screen can show what the
    /// agent is playing: its description, its personality, the scenarios it offers, and
    /// the file it was read from. Never its art — the `portrait` below is that art
    /// already reduced, so carrying the bytes too would be a second copy of one picture.
    card: Character,
    /// The scenario in play, `None` when the choice took `(none)` and the prompt
    /// carries no scenario clause at all. A card's own scenario is in play only when a
    /// scenario row named it, so even a card offering exactly one can be played with
    /// `None`.
    scenario: Option<String>,
    /// The opening the choice named: one of the card's openings — its own `first_mes`
    /// when it writes one, or one of the alternates it offers — or `None` when the card
    /// offers no opening at all. This is a turn of the conversation the choice opens,
    /// not part of the prompt — the character says it, so it belongs to the history and
    /// to no request of its own.
    opening: Option<String>,
    prompt: String,
    /// The card's `post_history_instructions`: the text the model should read last
    /// before it writes. Held apart from `prompt` because it does not join that string —
    /// the request is the only place the two meet, folded into the one system message at
    /// composition time. A card that wrote nothing holds an empty string here, and
    /// [`App::persona_post_history`] is what turns that emptiness into absence.
    post_history: String,
    /// The card's art already reduced to a drawable grid, `None` for a card that
    /// carries no art or carries one that will not decode. Held decoded rather than
    /// as bytes because the reduction is done once, when the character is chosen, and
    /// then asked again on every frame a window is resized.
    portrait: Option<crate::portrait::Portrait>,
}

impl Persona {
    /// The portrait this character was drawn from, `None` when its card carried no art
    /// or carried art that would not decode.
    #[must_use]
    pub fn portrait(&self) -> Option<&crate::portrait::Portrait> {
        self.portrait.as_ref()
    }

    /// The composed prompt with its `{{char}}`/`{{user}}` macros expanded for the names
    /// in force: the character's own name, and the user name the settings carry.
    #[must_use]
    pub fn prompt_for(&self, user_name: &str) -> String {
        expand_macros(&self.prompt, &self.card.name, user_name)
    }

    /// The card's post-history text with its `{{char}}`/`{{user}}` macros expanded for the
    /// names in force, the same treatment [`Persona::prompt_for`] gives the prompt. A card
    /// that wrote nothing returns an empty string; whether that counts as absent is the
    /// caller's gate, not this accessor's.
    #[must_use]
    pub fn post_history_for(&self, user_name: &str) -> String {
        expand_macros(&self.post_history, &self.card.name, user_name)
    }

    /// The card the persona was composed from, as the F4 screen shows it.
    #[must_use]
    pub fn card(&self) -> &Character {
        &self.card
    }
}

/// Which list the F3 screen is showing: the cards on disk, the scenarios of the one
/// chosen from that list, or the openings that same card offers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CharStep {
    Characters,
    Scenario,
    Greeting,
}

/// What Enter on the F3 screen resolved to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CharPick {
    /// The card has another list of its own to walk: the screen moved to its scenario
    /// list or its opening list and nothing is committed yet.
    Stepped,
    /// A final choice, composed and ready to install. Boxed because the persona now
    /// carries its card's text as well, and a step or a clear would otherwise pay for
    /// the largest variant on every row of the picker.
    Chosen(Box<Persona>),
    /// The `(none)` row: the persona is cleared.
    Clear,
}

/// A card's opening count at which the picker asks which opening starts the
/// conversation. Two: a card with a single opening — its own `first_mes`, or one
/// alternate when it writes no `first_mes` — opens with that and there is nothing to
/// choose between, so the step would only restate the conversation it is about to
/// start.
const MULTI_OPENING_MIN: usize = 2;

/// The persona a card, a chosen scenario and a chosen opening compose. A `None`
/// scenario puts no scenario clause in the prompt at all — which is what the picker's
/// `(none)` row means — and a `Some` one appends the scenario the scenario list's row
/// named, the only way a card's scenario is ever played. A `None` opening seeds no turn
/// into the conversation.
#[must_use]
fn compose_persona(
    character: &Character,
    scenario: Option<&str>,
    opening: Option<&str>,
) -> Persona {
    Persona {
        // The card travels with its text and without its art: the bytes are the
        // portrait's source, and the persona holds the portrait, not a second copy.
        card: Character {
            art: None,
            ..character.clone()
        },
        scenario: scenario.map(str::to_string),
        opening: opening.map(str::to_string),
        prompt: character.system_prompt(scenario),
        // Carried verbatim: the parser does not trim, so the blank gate lives in
        // `App::persona_post_history`, where "wrote only spaces" and "wrote nothing"
        // collapse to the same absence.
        post_history: character.post_history.clone(),
        // Reducing the card's art is arithmetic, not I/O: the bytes came off disk with
        // the card, so the portrait is settled here — once per choice — and every later
        // resize only re-measures it. A card whose art will not decode composes the same
        // persona with no portrait, exactly as the card itself loaded.
        portrait: character
            .art
            .as_deref()
            .and_then(crate::portrait::Portrait::from_png),
    }
}

/// The F3 screen's picking state: the cards scanned when it opened and where the
/// caret is. Nothing reaches the app until [`App::pick_character`] commits, so Esc
/// leaves the persona untouched. The cards and the scenarios lead with `(none)`, the
/// way out of that list, so on those two steps the caret's index is one past the entry
/// it names; the opening step has no way-out row — its rows are the card's openings
/// themselves — because Left already leaves it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CharScreen {
    characters: Vec<Character>,
    step: CharStep,
    /// Row the caret is on within the current step.
    selected: usize,
    /// Index into `characters` of the card whose scenarios and openings the later
    /// steps list.
    chosen: usize,
    /// Row the scenario step left its caret on, which is the scenario the eventual
    /// commit plays: row 0 is `(none)`, no scenario clause, and row n names
    /// `scenarios()[n - 1]`. The commit no longer happens on that step's Enter, because
    /// a card with two or more openings walks on to them, so the choice has to be held
    /// across the opening step — and a card whose scenario list was never shown offers
    /// no scenario at all, which is exactly what row 0 holds.
    chosen_scenario: usize,
}

impl CharScreen {
    /// Start on the cards with the caret on the character already in play, so
    /// reopening the screen shows what the agent is answering as. Identity is the
    /// card path, not its display name: two cards may deliberately share a name.
    #[must_use]
    pub fn new(characters: Vec<Character>, active: Option<&Path>) -> Self {
        let selected = characters
            .iter()
            .position(|card| Some(card.path.as_path()) == active)
            .map_or(0, |index| index + 1);
        Self {
            characters,
            step: CharStep::Characters,
            selected,
            chosen: 0,
            chosen_scenario: 0,
        }
    }

    /// The list the screen is showing.
    #[must_use]
    pub fn step(&self) -> CharStep {
        self.step
    }

    /// Index of the row the caret is on.
    #[must_use]
    pub fn selected(&self) -> usize {
        self.selected
    }

    /// The cards the screen lists, in the order the scan sorted them.
    #[must_use]
    pub fn characters(&self) -> &[Character] {
        &self.characters
    }

    /// The scenarios the chosen card offers; row 0 of the scenario step is `(none)`,
    /// so these entries begin at row 1.
    #[must_use]
    pub fn scenarios(&self) -> &[String] {
        self.characters
            .get(self.chosen)
            .map_or(&[], |card| card.scenarios.as_slice())
    }

    /// The card whose scenarios and openings the later steps list.
    #[must_use]
    pub fn chosen_card(&self) -> Option<&Character> {
        self.characters.get(self.chosen)
    }

    /// The openings the chosen card offers, its own first when it writes one: they are
    /// the opening step's rows exactly, one apiece, with no way-out row ahead of them.
    #[must_use]
    pub fn openings(&self) -> Vec<&str> {
        self.characters
            .get(self.chosen)
            .map_or_else(Vec::new, |card| card.openings())
    }

    /// Rows the current step shows: the way-out row plus the entries on the two lists
    /// that have one, and the openings alone on the step that does not.
    #[must_use]
    pub fn row_count(&self) -> usize {
        match self.step {
            CharStep::Characters => self.characters.len() + 1,
            CharStep::Scenario => self.scenarios().len() + 1,
            CharStep::Greeting => self.openings().len(),
        }
    }

    /// Move the caret one row; the first and last row stop it rather than wrapping,
    /// as on the configuration screen.
    pub fn move_selection(&mut self, direction: Direction) {
        match direction {
            Direction::Up => self.selected = self.selected.saturating_sub(1),
            Direction::Down => {
                self.selected = (self.selected + 1).min(self.row_count() - 1);
            }
        }
    }

    /// Return from a card's opening list or scenario list to the list it came from,
    /// leaving the caret on the row it came from. From the openings Left goes to the
    /// scenarios when a scenario list was ever shown — which is exactly when the card
    /// offers at least one scenario — and straight back to the cards when it was not,
    /// since a card with no scenario at all was walked into the openings directly.
    pub fn step_back(&mut self) {
        match self.step {
            CharStep::Greeting => {
                let shown = !self.characters[self.chosen].scenarios.is_empty();
                self.step = if shown {
                    CharStep::Scenario
                } else {
                    CharStep::Characters
                };
                self.selected = if shown {
                    self.chosen_scenario
                } else {
                    self.chosen + 1
                };
            }
            CharStep::Scenario => {
                self.step = CharStep::Characters;
                self.selected = self.chosen + 1;
            }
            CharStep::Characters => {}
        }
    }

    /// Apply Enter on the caret's row. `(none)` clears. A card offering at least one
    /// scenario steps to its scenario list, because that list leads with `(none)`: even
    /// a card with exactly one story then has two rows to choose between, its story and
    /// no story. A card with no scenario and fewer than [`MULTI_OPENING_MIN`] openings
    /// commits at once, seeding its one opening when it has exactly one; one with
    /// several openings steps to its opening list — the scenarios first, since the
    /// opening is played against whichever scenario survives. The scenario step records
    /// its row and steps on to the openings when the card has them; the opening step
    /// commits the opening its row names, the card's own first when it writes one.
    #[must_use]
    pub fn pick(&mut self) -> CharPick {
        match self.step {
            CharStep::Characters if self.selected == 0 => CharPick::Clear,
            CharStep::Characters => {
                let index = self.selected - 1;
                let card = &self.characters[index];
                let next = if !card.scenarios.is_empty() {
                    Some(CharStep::Scenario)
                } else if card.openings().len() >= MULTI_OPENING_MIN {
                    Some(CharStep::Greeting)
                } else {
                    None
                };
                match next {
                    Some(step) => {
                        self.chosen = index;
                        // The scenario caret always starts on `(none)`, and a card that
                        // skipped that list has no scenario for the row to hold.
                        self.chosen_scenario = 0;
                        self.step = step;
                        self.selected = 0;
                        CharPick::Stepped
                    }
                    None => {
                        // No scenario reached here, since any card offering one was asked
                        // which to play; the openings are the card's own first when it
                        // writes one, or none at all.
                        CharPick::Chosen(Box::new(compose_persona(
                            card,
                            None,
                            card.openings().first().copied(),
                        )))
                    }
                }
            }
            CharStep::Scenario => {
                // The row is recorded before the step moves, so the scenario it named
                // is still the one the commit plays after the openings are chosen.
                self.chosen_scenario = self.selected;
                let ask_openings =
                    self.characters[self.chosen].openings().len() >= MULTI_OPENING_MIN;
                if ask_openings {
                    self.step = CharStep::Greeting;
                    self.selected = 0;
                    return CharPick::Stepped;
                }
                let (card, scenario_row) = (&self.characters[self.chosen], self.chosen_scenario);
                let scenario =
                    (scenario_row > 0).then(|| card.scenarios[scenario_row - 1].as_str());
                // Fewer than two openings reached here, so the card either has the one
                // opening this commits with or has none to seed.
                CharPick::Chosen(Box::new(compose_persona(
                    card,
                    scenario,
                    card.openings().first().copied(),
                )))
            }
            CharStep::Greeting => {
                let (card, scenario_row, opening_row) = (
                    &self.characters[self.chosen],
                    self.chosen_scenario,
                    self.selected,
                );
                let scenario =
                    (scenario_row > 0).then(|| card.scenarios[scenario_row - 1].as_str());
                // The caret stops at [`row_count`], which is the openings' own count on
                // this step, so the row always names one of them.
                CharPick::Chosen(Box::new(compose_persona(
                    card,
                    scenario,
                    Some(card.openings()[opening_row]),
                )))
            }
        }
    }
}

/// A popup's scrolling state: how far its content is scrolled. The F4 persona screen and
/// the F1 help screen both show prose in a viewport, so both keep one of these; what
/// they show is static or already in play, so there is nothing to pick and nothing to
/// commit — only a viewport to move. Their display lines are wrapped to the popup's
/// width in `ui`, so how many of them exist is never known here; the offset is, and `ui`
/// clamps the window it cuts, which is what keeps a screen scrolled past its own content
/// — or past a resize that made the popup taller — on the last page instead of a blank
/// one.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ScrollScreen {
    /// Display lines the view sits below the first line of the content.
    offset: usize,
}

impl ScrollScreen {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// How far the view is scrolled, in display lines.
    #[must_use]
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// Move the view `step` display lines. Both ends stop: the first line is never
    /// scrolled past, and past the last the counter only grows, which `ui` reads as the
    /// last page.
    pub fn scroll(&mut self, direction: Direction, step: usize) {
        match direction {
            Direction::Up => self.offset = self.offset.saturating_sub(step),
            Direction::Down => self.offset = self.offset.saturating_add(step),
        }
    }

    /// Back to the first line. There is no matching jump to the last: the line count
    /// belongs to `ui`'s wrap, so a sentinel standing for "the bottom" would leave the
    /// page key after it inert until the sentinel wore off.
    pub fn scroll_top(&mut self) {
        self.offset = 0;
    }
}

/// A send waiting for the reply ahead of it: registered at submit, but not recorded as a
/// user turn until its own request dispatches, so an earlier request never carries it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct QueuedSend {
    pub(crate) id: RequestId,
    pub(crate) text: String,
    pub(crate) order: u64,
}

/// Mutable UI state.
#[derive(Debug, Default)]
pub struct App {
    pub messages: Vec<Message>,
    pub input: String,
    /// Byte offset of the composer caret. It is kept on a UTF-8 boundary; the
    /// companion length detects direct input fixtures that assign the public buffer.
    input_caret: usize,
    input_caret_input_len: usize,
    pub quit: bool,
    /// Sends submitted while another reply was in flight, in submission order. They are
    /// not in `messages` — and so not in any request's history — until they dispatch.
    queued: VecDeque<QueuedSend>,
    /// In-progress replies in submission order; display-only and never part of
    /// [`App::history`].
    partials: Vec<Reply>,
    /// One metadata entry per `messages` entry. Keeping this beside the public wire
    /// messages avoids changing the agent protocol or its many test fixtures.
    message_meta: Vec<MessageMeta>,
    /// Monotonic display-order allocator for requests and non-request notices.
    next_order: u64,
    /// Lines the history view is pulled up from the bottom; 0 pins it to the
    /// newest content, [`usize::MAX`] means as far up as the content allows.
    scrollback: usize,
    /// Height of the scrollable viewport, set by the event loop each iteration;
    /// only used to size the scroll steps.
    viewport_height: u16,
    /// The endpoint settings in force: seeded from the environment, then edited by
    /// the F2 screen. The budget readout and the backend are both built from it.
    config: Config,
    /// The F2 screen's editing state while it is open; `None` while chatting.
    config_screen: Option<ConfigScreen>,
    /// The directory the F3 screen picks from, as [`Config::characters_dir`] named it
    /// and the event loop found it on disk. `None` leaves the feature off — which is
    /// also what a row naming something that is not a directory gives, so the key is
    /// never offered against a path with no cards behind it. The confirmation is the
    /// loop's, because this module does no I/O.
    characters_dir: Option<PathBuf>,
    /// The `Me` card that directory's scan partitioned out: who is talking to the
    /// character, never a character to talk to. `None` while no such card was found, or
    /// while no directory is configured at all.
    self_card: Option<Character>,
    /// That card's art already reduced to a drawable grid, settled once when the card is
    /// installed — the same reasoning [`compose_persona`] gives for a character: the
    /// bytes are the portrait's source, so a resize only re-measures what was decoded
    /// once.
    self_portrait: Option<crate::portrait::Portrait>,
    /// The F3 screen's picking state while it is open; `None` while chatting.
    char_screen: Option<CharScreen>,
    /// The F4 screen's scrolling state while it is open; `None` while chatting.
    persona_screen: Option<ScrollScreen>,
    /// The F1 screen's scrolling state while it is open; `None` otherwise. Help can be
    /// opened over another popup, whose own state stays as it was behind it.
    help_screen: Option<ScrollScreen>,
    /// The character the agent answers as; `None` leaves it playing itself.
    persona: Option<Persona>,
    /// What the endpoint itself counted for the last conversation this app sent, kept
    /// beside the estimate this module would have made of those same turns at that moment;
    /// [`prompt_cost`] prices the budget from it. Cleared wherever a conversation ends,
    /// because the measurement describes turns that are no longer on record.
    prompt_anchor: Option<PromptAnchor>,
    /// The context window the endpoint reported for the model in use, `None` until a probe
    /// says otherwise or the endpoint reports nothing. This is the ceiling the model
    /// actually has, which is what a recap request has to fit inside — `DP_CONTEXT_LIMIT`
    /// is the budget the user chose, and the two disagree whenever the setting is left above
    /// what the server will serve.
    context_window: Option<usize>,
    /// Which backend the window probes answer for. A probe from a backend that has since
    /// been replaced is dropped rather than pricing the current endpoint by a stale
    /// measurement.
    backend_epoch: u64,
    /// Token totals of the most recent request that reported any, kept for the
    /// prompt-cache readout after compaction too: that figure describes the
    /// request, not the conversation on record.
    last_usage: Option<Usage>,
    /// Completion tokens summed over every settled reply, the numerator of the
    /// session average TPS.
    session_tokens: usize,
    /// Streaming spans summed over every settled reply, in nanoseconds; the
    /// session average TPS' denominator, and its being non-zero is what says at
    /// least one reply has settled.
    session_nanos: u128,
    /// Tokens/second of the most recently settled reply, shown while idle.
    last_tps: Option<f64>,
    /// How many compactions have reshaped the history. A recap carries the value it
    /// was produced under, so a recap overtaken by a newer one is dropped instead of
    /// applied to messages it never described.
    compactions: RecapGeneration,
    /// Recap attempts that failed one after another. A summarizer that cannot produce a
    /// recap at all cannot be asked again on every send: that turns one broken recap into
    /// a chat that never answers, with the same failure scrolled past each time.
    recap_failures: u32,
}

/// Failed recap attempts in a row before the attempts are called off. Three is enough to
/// tell a summarizer that is merely having one bad turn from one that cannot do the job at
/// all, and small enough that the user is not asked to sit through a long run of the same
/// failure before the app says so.
const RECAP_FAILURE_LIMIT: u32 = 3;

/// How long a reply must have been streaming before its live rate is reported.
/// Below this the chars/4 numerator over a tiny span swings by orders of magnitude;
/// the session average carries the honest figure until then.
const LIVE_TPS_WINDOW: Duration = Duration::from_millis(500);

/// Shortest span a settled rate is reported over. Below it the estimate over the
/// span swings by orders of magnitude — a one-shot reply arrives as a single delta,
/// leaving a window of microseconds — so the request span stands in instead.
const MIN_RATE_SPAN: Duration = Duration::from_millis(100);

/// The span a settled reply's rate is measured over: its streamed window when that
/// is long enough to mean something, otherwise the whole request span (queue and
/// prompt-eval included), and `None` when even that is negligible.
#[must_use]
fn settle_span(begun: Instant, started: Instant, now: Instant) -> Option<Duration> {
    let streamed = now.saturating_duration_since(started);
    if streamed >= MIN_RATE_SPAN {
        return Some(streamed);
    }
    let request = now.saturating_duration_since(begun);
    (request >= MIN_RATE_SPAN).then_some(request)
}

/// What committing the configuration draft did, so the event loop knows which work
/// the change requires: nothing, a local-only install without rebuilding the backend
/// (portrait rendering or the session/export paths), a backend rebuild, or — for a
/// language switch — a backend rebuild plus dropping every reply in flight and queued,
/// since the conversation they belong to has just been wiped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Applied {
    Unchanged,
    /// A local-only change: install the config and summary without rebuilding the
    /// agent, advancing the epoch, or touching measurements. Covers portrait and the
    /// session/export paths.
    RenderOnly,
    Reconfigured,
    FreshConversation,
}

/// The picker's resolved commitment before any state is installed. `Fresh` carries the
/// candidate persona (`None` for `(none)`); the event loop builds the candidate agent
/// from it before calling [`App::commit_character`], so a failed build leaves the old
/// persona, history, and agent untouched.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CharacterChange {
    NoChange,
    Fresh(Option<Box<Persona>>),
}

/// A validated F2 draft and the action it requests. The event loop builds the candidate
/// agent first and calls [`App::commit_config`] only after that build succeeds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigChange {
    pub action: Applied,
    pub config: Config,
}

/// Keep the composer's UTF-8 boundary operations aligned with the F2 editor.
fn caret_boundary(text: &str, caret: usize) -> usize {
    config::caret_boundary(text, caret)
}

fn previous_char_boundary(text: &str, caret: usize) -> usize {
    config::previous_char_boundary(text, caret)
}

fn next_char_boundary(text: &str, caret: usize) -> usize {
    config::next_char_boundary(text, caret)
}

impl App {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_message(&mut self, role: Role, content: impl Into<String>) {
        let label = self.actor_label(role).to_string();
        let order = self.allocate_order();
        self.push_message_with_meta(
            Message {
                parts: Vec::new(),
                role,
                content: content.into(),
            },
            MessageMeta {
                order,
                label: Some(label),
                ..MessageMeta::default()
            },
        );
    }

    fn allocate_order(&mut self) -> u64 {
        let order = self.next_order;
        self.next_order = self.next_order.wrapping_add(1);
        order
    }

    fn push_message_with_meta(&mut self, message: Message, meta: MessageMeta) {
        self.messages.push(message);
        self.message_meta.push(meta);
    }

    /// Rebuild a committed message from a session file at startup, keeping the actor
    /// label captured when it was committed and any typed parts. Pure state: no I/O, no
    /// request, and it never enters the wire history — compaction and the recap see it
    /// as an ordinary stored turn.
    pub fn push_restored(&mut self, message: Message, label: Option<String>) {
        let order = self.allocate_order();
        let label = Some(label.unwrap_or_else(|| self.actor_label(message.role).to_string()));
        self.push_message_with_meta(
            message,
            MessageMeta {
                order,
                label,
                ..MessageMeta::default()
            },
        );
    }

    fn push_request_message(
        &mut self,
        role: Role,
        content: impl Into<String>,
        parts: Vec<Part>,
        id: RequestId,
        order: u64,
        phase: TurnPhase,
    ) {
        let label = self.actor_label(role).to_string();
        self.push_message_with_meta(
            Message {
                parts,
                role,
                content: content.into(),
            },
            MessageMeta {
                order,
                request: Some(id),
                phase,
                label: Some(label),
            },
        );
    }

    /// Display metadata aligned with `messages`; the UI uses it for ordering and
    /// commit-time labels, never for the wire history.
    #[must_use]
    pub(crate) fn message_metadata(&self) -> &[MessageMeta] {
        &self.message_meta
    }

    /// Replace the composer buffer and put its caret at the end. This is used when
    /// a failed request hands its prompt back to the user.
    pub fn set_input(&mut self, text: String) {
        self.input = text;
        self.input_caret = self.input.len();
        self.input_caret_input_len = self.input.len();
    }

    /// Byte offset of the caret, clamped to a UTF-8 boundary. If a test or caller
    /// changed the public buffer directly, its new tail is the useful caret position.
    #[must_use]
    pub fn input_caret(&self) -> usize {
        if self.input_caret_input_len == self.input.len() {
            caret_boundary(&self.input, self.input_caret)
        } else {
            self.input.len()
        }
    }

    /// Bring the caret up to date after a direct public-buffer mutation, then clamp it.
    fn sync_input_caret(&mut self) {
        if self.input_caret_input_len != self.input.len() {
            self.input_caret = self.input.len();
            self.input_caret_input_len = self.input.len();
        }
        self.input_caret = caret_boundary(&self.input, self.input_caret);
    }

    /// Insert text at the caret, rather than always appending at the tail.
    pub fn insert_str(&mut self, text: &str) {
        self.sync_input_caret();
        let caret = self.input_caret;
        self.input.insert_str(caret, text);
        self.input_caret = caret + text.len();
        self.input_caret_input_len = self.input.len();
    }

    pub fn insert_char(&mut self, c: char) {
        self.sync_input_caret();
        let caret = self.input_caret;
        self.input.insert(caret, c);
        self.input_caret = caret + c.len_utf8();
        self.input_caret_input_len = self.input.len();
    }

    /// Move one Unicode scalar left or right. Byte offsets, rather than character
    /// counts, keep insertion and deletion correct for non-ASCII input.
    pub fn move_input_caret(&mut self, backward: bool) {
        self.sync_input_caret();
        let caret = self.input_caret;
        self.input_caret = if backward {
            previous_char_boundary(&self.input, caret)
        } else {
            next_char_boundary(&self.input, caret)
        };
    }

    pub fn backspace(&mut self) {
        self.sync_input_caret();
        let caret = self.input_caret;
        let start = previous_char_boundary(&self.input, caret);
        if start != caret {
            self.input.replace_range(start..caret, "");
            self.input_caret = start;
            self.input_caret_input_len = self.input.len();
        }
    }

    /// Insert bracketed paste literally, normalizing only its line endings. Newlines
    /// remain in the composer and become part of a sent message.
    pub fn paste_input(&mut self, text: &str) {
        let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
        self.insert_str(&normalized);
    }

    pub fn clear_input(&mut self) {
        self.input.clear();
        self.input_caret = 0;
        self.input_caret_input_len = 0;
    }

    pub fn quit(&mut self) {
        self.quit = true;
    }

    /// What an outstanding reply is doing, or `None` when none is. The partials *are*
    /// that set: there is no second counter to keep in step with them. With several
    /// outstanding, one whose deltas have started makes the whole exchange started.
    #[must_use]
    pub fn reply_phase(&self) -> Option<ReplyPhase> {
        if self.partials.is_empty() {
            return None;
        }
        Some(
            if self.partials.iter().any(|reply| reply.started.is_some()) {
                ReplyPhase::Streaming
            } else {
                ReplyPhase::Waiting
            },
        )
    }

    /// Register a new in-flight reply under `id` with an empty partial, recording the
    /// `prompt` its request carries. Production dispatch uses `begin_with_order` so
    /// request and display metadata stay shared; this direct helper is for state tests.
    #[cfg(test)]
    pub fn begin(&mut self, id: RequestId, prompt: String) {
        let order = self.allocate_order();
        self.begin_with_order(id, prompt, order);
    }

    fn begin_with_order(&mut self, id: RequestId, prompt: String, order: u64) {
        self.partials.push(Reply {
            id,
            text: String::new(),
            order,
            prompt,
            begun: Instant::now(),
            started: None,
        });
    }

    /// Hold a send until the reply ahead of it finishes. It is not recorded as a user
    /// turn yet: a message sent while a reply streams must not enter that reply's
    /// request, nor any other request dispatched before its own.
    pub fn queue_send(&mut self, id: RequestId, text: String) {
        let order = self.allocate_order();
        self.queued.push_back(QueuedSend { id, text, order });
    }

    /// Dispatch the oldest held send: record its user turn and register its reply, so a
    /// request built from the history ends at its own question. `None` when nothing is
    /// waiting; the caller sends this one id.
    pub fn dispatch_next(&mut self) -> Option<RequestId> {
        let send = self.queued.pop_front()?;
        self.push_request_message(
            Role::User,
            send.text.clone(),
            Vec::new(),
            send.id,
            send.order,
            TurnPhase::User,
        );
        self.begin_with_order(send.id, send.text, send.order);
        Some(send.id)
    }

    /// The turns a held send will record, in submission order, for the history view.
    /// The renderer uses `queued_sends` directly; this projection is for state tests.
    #[cfg(test)]
    pub fn queued_turns(&self) -> impl Iterator<Item = &str> + '_ {
        self.queued.iter().map(|send| send.text.as_str())
    }

    /// Queued sends with their stable request/display metadata for the renderer.
    pub(crate) fn queued_sends(&self) -> impl Iterator<Item = &QueuedSend> + '_ {
        self.queued.iter()
    }

    /// Append a streamed delta to the partial registered for `id`; unknown ids are
    /// ignored (their reply was already finalized). The first delta stamps the
    /// reply's start, which is the window the live TPS is measured over.
    pub fn append_delta(&mut self, id: RequestId, text: &str) {
        if let Some(reply) = self.partials.iter_mut().find(|reply| reply.id == id) {
            if reply.started.is_none() {
                reply.started = Some(Instant::now());
            }
            reply.text.push_str(text);
        }
    }

    /// Close the reply for `id`: drop its partial, record the finalized agent turn
    /// (or a system error), release its in-flight slot, and — only for a reply that
    /// succeeded and emitted at least one delta — fold its throughput into the
    /// session totals. `measured` is the server's completion-token count when it
    /// reported one; otherwise the streamed text is estimated with
    /// [`estimate_stream_tokens`].
    ///
    /// A reply whose streamed window is too short to read — a one-shot response, or
    /// deltas that arrived in a burst — is timed from the moment it was sent instead,
    /// so the figure includes queue and prompt-eval; if that span is negligible too,
    /// no rate is recorded rather than an absurd one. An id with no in-flight partial
    /// (a late or duplicate finish, a canceled reply) is ignored.
    ///
    /// A reply that errors after streaming keeps the text that already reached the
    /// screen, followed by a system notice. A reply that succeeds with no text, or whose
    /// streamed text is only whitespace, is a failure like any other — never an empty
    /// agent turn — and is handled as one from here on. Neither case contributes to the
    /// averages: a failed span is truncated, so its rate would be meaningless.
    ///
    /// `finalize` is the compatibility wrapper using the current epoch. Event-loop
    /// replies use [`Self::finalize_for_epoch`] with their spawn epoch so stale replies
    /// cannot record metrics in a newer backend.
    ///
    /// A reply that errors with nothing streamed and nothing else in flight or queued
    /// undoes its own exchange instead, when the input line is free and its prompt is
    /// still on record: that user turn is removed and its text goes back to the input,
    /// where Enter sends it again.
    #[cfg(test)]
    pub fn finalize(
        &mut self,
        id: RequestId,
        result: Result<String, AgentError>,
        measured: Option<usize>,
    ) {
        let epoch = self.backend_epoch;
        self.finalize_for_epoch(id, result, Vec::new(), measured, epoch);
    }

    /// Settle a reply produced by `epoch`. The visible turn is always settled for a
    /// pending request id; only the current backend may change usage, recap failure
    /// counters, or throughput measurements.
    pub fn finalize_for_epoch(
        &mut self,
        id: RequestId,
        result: Result<String, AgentError>,
        parts: Vec<Part>,
        measured: Option<usize>,
        epoch: u64,
    ) {
        let record_metrics = epoch == self.backend_epoch;
        let Some(partial) = self
            .partials
            .iter()
            .position(|reply| reply.id == id)
            .map(|pos| self.partials.remove(pos))
        else {
            return;
        };

        let Reply {
            begun,
            started,
            text,
            prompt,
            order,
            ..
        } = partial;
        // An endpoint that answered with nothing produced no turn, so it failed — however
        // the request itself ended. Normalized here, it takes the same path as every other
        // failure: the message back to the input line when that is possible. Trim only for
        // this predicate; valid whitespace inside a real answer is never rewritten.
        let text_empty = text.trim().is_empty();
        let result = match result {
            Ok(content) if !reply_has_content(&content, &parts) => Err(AgentError::EmptyReply),
            result => result,
        };
        let ok = result.is_ok();
        match result {
            Ok(content) => {
                self.push_request_message(Role::Agent, content, parts, id, order, TurnPhase::Agent)
            }
            Err(error) => {
                // A failed recap is counted here because this is the one place every
                // recap outcome lands: the loop hands back a failed recap exactly as it
                // hands back a failed reply.
                let called_off = record_metrics
                    && matches!(error, AgentError::Summarize(_) | AgentError::EmptySummary)
                    && self.recap_failed();
                // Nothing arrived, nothing else is in flight or queued, and the input
                // is free: the exchange never happened, so take it back out of the
                // history and hand its text to the input line. Any of those failing
                // leaves the turn on record, and the notice says which happened.
                let restored = text_empty
                    && self.partials.is_empty()
                    && self.queued.is_empty()
                    && self.input.trim().is_empty()
                    && self.undo_user_turn(&prompt);
                let texts = self.texts();
                if restored {
                    self.set_input(prompt);
                    self.push_message(
                        Role::System,
                        lang::fill(texts.notice_agent_error_retry, &[&error]),
                    );
                } else {
                    // Keep what the user already saw, then say why it stopped short.
                    if !text_empty {
                        self.push_request_message(
                            Role::Agent,
                            text.clone(),
                            Vec::new(),
                            id,
                            order,
                            TurnPhase::Agent,
                        );
                    }
                    // A send that streamed nothing and stayed on record is still in
                    // the history to resend; say so rather than leave it implied.
                    let kept = if text_empty {
                        texts.notice_agent_error_kept_suffix
                    } else {
                        ""
                    };
                    self.push_message(
                        Role::System,
                        lang::fill(texts.notice_agent_error, &[&error, &kept]),
                    );
                }
                // Said once, at the moment it starts: after this the app sends without a
                // recap, which is the only way a session with a broken summarizer keeps
                // answering at all, so the user learns the budget is now unguarded from the
                // notice rather than from a refused request.
                if called_off {
                    let (prompt, _) = self.budget_tokens();
                    let ceiling = self.effective_limit().unwrap_or_default();
                    self.push_message(
                        Role::System,
                        lang::fill(
                            texts.notice_recap_blocked,
                            &[&RECAP_FAILURE_LIMIT, &prompt, &ceiling],
                        ),
                    );
                }
            }
        }
        if ok
            && record_metrics
            && let Some(started) = started
            && let Some(span) = settle_span(begun, started, Instant::now())
        {
            let tokens = measured.unwrap_or_else(|| estimate_stream_tokens(&text));
            self.settle_reply(tokens, span);
        }
    }

    /// Remove the last user turn whose content is exactly `prompt`, reporting whether
    /// such a turn was on record. Only the newest match goes: an older turn with the
    /// same text belongs to an exchange that did not just fail.
    fn undo_user_turn(&mut self, prompt: &str) -> bool {
        match self
            .messages
            .iter()
            .rposition(|message| message.role == Role::User && message.content == prompt)
        {
            Some(index) => {
                self.messages.remove(index);
                if index < self.message_meta.len() {
                    self.message_meta.remove(index);
                }
                true
            }
            None => false,
        }
    }

    /// Abort an in-flight reply: keep the text that already reached the screen, note
    /// the cancellation, and release its slot. Unknown ids are ignored, and a
    /// canceled reply stays out of the throughput averages.
    pub fn cancel(&mut self, id: RequestId) {
        let Some(position) = self.partials.iter().position(|reply| reply.id == id) else {
            return;
        };
        let reply = self.partials.remove(position);
        if !reply.text.trim().is_empty() {
            self.push_request_message(
                Role::Agent,
                reply.text,
                Vec::new(),
                reply.id,
                reply.order,
                TurnPhase::Agent,
            );
        }
        self.push_message(Role::System, self.texts().notice_reply_canceled);
    }

    /// Fold one settled reply into the session totals: `tokens` over `span`. The
    /// span is a parameter, not a clock read, so the arithmetic is testable without
    /// a wall clock; a zero span is floored to one nanosecond so the rate stays
    /// finite.
    pub fn settle_reply(&mut self, tokens: usize, span: Duration) {
        let nanos = span.as_nanos().max(1);
        let tps = (tokens as f64 * 1e9) / nanos as f64;
        self.session_tokens = self.session_tokens.saturating_add(tokens);
        self.session_nanos = self.session_nanos.saturating_add(nanos);
        self.last_tps = Some(tps);
    }

    /// In-progress replies in submission order, for display only.
    #[must_use]
    pub fn partials(&self) -> &[Reply] {
        &self.partials
    }

    /// Whether `id` still has an in-flight reply. A late or duplicate finish for an id
    /// that already settled is not pending and must not move any readout.
    #[must_use]
    pub fn is_pending(&self, id: RequestId) -> bool {
        self.partials.iter().any(|reply| reply.id == id)
    }

    /// `(tokens so far, elapsed span)` for the newest in-flight reply that has
    /// started, measured at `now`; `None` when nothing is in flight, before its first
    /// delta, or while it is inside [`LIVE_TPS_WINDOW`].
    #[must_use]
    pub fn live_throughput(&self, now: Instant) -> Option<(usize, Duration)> {
        self.partials
            .iter()
            .rev()
            .find_map(|reply| {
                reply.started.map(|started| {
                    (
                        estimate_stream_tokens(&reply.text),
                        now.saturating_duration_since(started),
                    )
                })
            })
            .filter(|(_, span)| *span >= LIVE_TPS_WINDOW)
    }

    /// Tokens/second of the newest started in-flight reply, measured at `now`.
    #[must_use]
    pub fn live_tps(&self, now: Instant) -> Option<f64> {
        self.live_throughput(now)
            .map(|(tokens, span)| (tokens as f64 * 1e9) / span.as_nanos().max(1) as f64)
    }

    /// Tokens/second of the most recently settled reply.
    #[must_use]
    pub fn last_tps(&self) -> Option<f64> {
        self.last_tps
    }

    /// Tokens/second averaged over every settled reply; `None` until at least one
    /// has settled.
    #[must_use]
    pub fn session_tps(&self) -> Option<f64> {
        if self.session_nanos == 0 {
            return None;
        }
        Some((self.session_tokens as f64 * 1e9) / self.session_nanos as f64)
    }

    /// `(cached, prompt)` prompt-cache hit count from the last usage that reported
    /// cache detail; `None` when the endpoint never reported it.
    #[must_use]
    pub fn prompt_cache(&self) -> Option<(usize, usize)> {
        let usage = self.last_usage?;
        let details = usage.prompt_tokens_details?;
        Some((details.cached_tokens, usage.prompt_tokens))
    }

    /// Total tokens the endpoint reported for the most recent reply that reported
    /// any; `None` when no reply reported usage, or reported an all-zero total,
    /// which is not a measurement.
    #[must_use]
    pub fn last_total_tokens(&self) -> Option<usize> {
        self.last_usage
            .map(|usage| usage.total_tokens)
            .filter(|total| *total > 0)
    }

    /// How far the history view is pulled up from the bottom, in lines.
    #[must_use]
    pub fn scrollback(&self) -> usize {
        self.scrollback
    }

    /// Set the height of the scrollable viewport; the event loop refreshes it
    /// from the terminal size each iteration.
    pub fn set_viewport_height(&mut self, height: u16) {
        self.viewport_height = height;
    }

    /// Token budget for the conversation (`None` = unlimited), straight from the
    /// settings in force so the readout follows a configuration change.
    #[must_use]
    pub fn context_limit(&self) -> Option<usize> {
        self.config.context_budget()
    }

    /// The token budget compaction actually works to: the configured limit, pulled down to
    /// the window the endpoint reported when the window is the smaller of the two. A limit
    /// left above what the server will serve asks for a request the server refuses, so the
    /// smaller figure is the one worth compacting against. With no limit set the context is
    /// unlimited by the user's own choice, and a reported window does not overrule that.
    #[must_use]
    pub fn effective_limit(&self) -> Option<usize> {
        match (self.config.context_budget(), self.context_window) {
            (Some(limit), Some(window)) if window > 0 => Some(limit.min(window)),
            (limit, _) => limit,
        }
    }

    /// The endpoint settings in force.
    #[must_use]
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// The string table the interface speaks, fetched from the settings in force so
    /// every notice and label follows a configuration change the way the readout does.
    #[must_use]
    pub fn texts(&self) -> &'static Texts {
        self.config.texts()
    }

    /// The context window the endpoint reported, `None` while none is known.
    #[must_use]
    pub fn context_window(&self) -> Option<usize> {
        self.context_window
    }

    /// Record the window an endpoint reported for the model now in use.
    pub fn set_context_window(&mut self, window: usize) {
        // Zero is not a measurement: clearing the old value prevents a later probe
        // from inheriting a window that the endpoint just refused to report.
        self.context_window = (window > 0).then_some(window);
    }

    /// The backend generation a context-window probe is answered against.
    #[must_use]
    pub fn backend_epoch(&self) -> u64 {
        self.backend_epoch
    }

    /// A prompt-affecting card/profile change without a config edit. The endpoint
    /// window and session measurements stay intact; old replies and recaps are fenced
    /// off by the new epoch.
    pub fn prompt_changed(&mut self) {
        self.prompt_anchor = None;
        self.backend_epoch = self.backend_epoch.wrapping_add(1);
    }

    /// Forget the throughput, cache and token figures that describe the conversation
    /// being left. A fresh conversation starts with no measurement of its own until its
    /// first reply reports one.
    fn reset_session_metrics(&mut self) {
        self.last_usage = None;
        self.session_tokens = 0;
        self.session_nanos = 0;
        self.last_tps = None;
    }

    /// Whether recap attempts have been called off: [`RECAP_FAILURE_LIMIT`] of them failed
    /// one after another, and the last one has not been followed by a recap that worked.
    #[must_use]
    pub fn recap_blocked(&self) -> bool {
        self.recap_failures >= RECAP_FAILURE_LIMIT
    }

    /// Record one failed recap attempt. Returns whether this failure is the one that
    /// called the attempts off, which is the only moment worth saying so about.
    pub fn recap_failed(&mut self) -> bool {
        self.recap_failures = self.recap_failures.saturating_add(1);
        self.recap_failures == RECAP_FAILURE_LIMIT
    }

    /// A recap that came back says the summarizer is working again, so the attempts are
    /// offered once more from here.
    pub fn recap_succeeded(&mut self) {
        self.recap_failures = 0;
    }

    /// Seed the settings the F2 screen edits; called once at startup from the
    /// environment.
    pub fn set_config(&mut self, config: Config) {
        self.config = config;
    }

    /// Open the F2 screen over the chat, editing a draft copy of the settings. The
    /// "Your name" row is left off when a `Me` card already settles that name — see
    /// [`App::user_name_row_shown`].
    pub fn open_config(&mut self) {
        let screen = ConfigScreen::new(&self.config);
        self.config_screen = Some(if self.user_name_row_shown() {
            screen
        } else {
            screen.hide_name_row()
        });
    }

    /// Whether F2 still has a "Your name" row to offer: true unless a `Me` card with a
    /// name of its own is in play. Hiding the row rather than showing it inert is the
    /// deliberate choice — a row that takes keystrokes whose effect is discarded teaches
    /// the user that typing there does nothing, while a row that is absent says the name
    /// comes from somewhere else.
    #[must_use]
    pub fn user_name_row_shown(&self) -> bool {
        !self
            .self_card
            .as_ref()
            .is_some_and(|card| !card.name.trim().is_empty())
    }

    /// The open screen's editing state, `None` while chatting.
    #[must_use]
    pub fn config_screen(&self) -> Option<&ConfigScreen> {
        self.config_screen.as_ref()
    }

    /// Close the screen. `apply` commits its draft as the settings in force, and the
    /// return says what that changed: see [`Applied`]. `false` drops the draft.
    pub fn close_config(&mut self, apply: bool) -> Result<ConfigChange, config::ConfigError> {
        let Some(screen) = self.config_screen.as_ref() else {
            return Ok(ConfigChange {
                action: Applied::Unchanged,
                config: self.config.clone(),
            });
        };
        if !apply {
            self.config_screen = None;
            return Ok(ConfigChange {
                action: Applied::Unchanged,
                config: self.config.clone(),
            });
        }
        // Validation happens before the screen is taken: an invalid row stays open on
        // the offending field with its error, and the live config, agent, and epoch
        // have not been touched.
        let draft = match screen.try_draft() {
            Ok(draft) => draft,
            Err(error) => {
                if let Some(screen) = self.config_screen.as_mut() {
                    screen.set_error(error.clone());
                }
                return Err(error);
            }
        };
        self.config_screen = None;
        let action = self.config_action(&draft);
        Ok(ConfigChange {
            action,
            config: draft,
        })
    }

    /// Classify a valid draft without installing it. Endpoint identity, prompt-affecting
    /// changes, transport changes, and local-only changes take different paths.
    fn config_action(&self, draft: &Config) -> Applied {
        if draft == &self.config {
            return Applied::Unchanged;
        }
        if self.config.language.resolve(None) != draft.language.resolve(None) {
            return Applied::FreshConversation;
        }
        let backend_relevant = self.config.base_url == draft.base_url
            && self.config.model == draft.model
            && self.config.api_key == draft.api_key
            && self.config.stream == draft.stream
            && self.config.context_limit == draft.context_limit
            && self.config.user_name == draft.user_name
            && self.config.agent_name == draft.agent_name
            && self.config.characters_dir == draft.characters_dir
            && self.config.language == draft.language
            && self.config.connect_timeout_ms == draft.connect_timeout_ms
            && self.config.read_timeout_ms == draft.read_timeout_ms
            && self.config.plain_timeout_ms == draft.plain_timeout_ms
            && self.config.retry_policy == draft.retry_policy;
        if backend_relevant {
            Applied::RenderOnly
        } else {
            Applied::Reconfigured
        }
    }

    /// Install a draft only after the event loop has built its candidate agent.
    pub fn commit_config(&mut self, change: ConfigChange) -> Applied {
        if change.action == Applied::Unchanged {
            return Applied::Unchanged;
        }
        self.apply_config(change.config, change.action)
    }

    pub fn config_move(&mut self, direction: Direction) {
        if let Some(screen) = self.config_screen.as_mut() {
            screen.move_selection(direction);
        }
    }

    pub fn config_insert(&mut self, c: char) {
        if let Some(screen) = self.config_screen.as_mut() {
            screen.insert_char(c);
        }
    }

    pub fn config_backspace(&mut self) {
        if let Some(screen) = self.config_screen.as_mut() {
            screen.backspace();
        }
    }

    /// Paste into the focused F2 text row. Single-line values turn every logical
    /// line break into one space; paste outside an editable row is ignored by the
    /// event-loop focus check.
    pub fn config_paste(&mut self, text: &str) {
        let normalized = text
            .replace("\r\n", "\n")
            .replace('\r', "\n")
            .replace('\n', " ");
        if let Some(screen) = self.config_screen.as_mut() {
            screen.insert_str(&normalized);
        }
    }

    /// The ← and → keys on the open screen: they toggle the stream row, cycle the
    /// language, portrait, and retry policy rows, and do nothing to a row that is
    /// edited by typing.
    pub fn config_arrow(&mut self, backward: bool) {
        let Some(screen) = self.config_screen.as_mut() else {
            return;
        };
        match config::Field::ORDER[screen.selected()] {
            config::Field::Stream => screen.set_stream(!backward),
            config::Field::Language => screen.cycle_language(backward),
            config::Field::Portrait => screen.cycle_portrait(backward),
            config::Field::RetryPolicy => screen.cycle_retry(backward),
            _ => screen.move_caret(backward),
        }
    }

    /// Install a previously validated draft after its candidate agent exists. Endpoint
    /// identity changes reset endpoint-scoped measurements; prompt-affecting changes
    /// clear the prompt anchor while keeping the endpoint window and session metrics;
    /// a token-limit change keeps measurements but reopens recap attempts; transport
    /// only changes keep every measurement and the anchor. A local-only change never
    /// rebuilds or bumps the backend epoch.
    #[must_use]
    fn apply_config(&mut self, draft: Config, action: Applied) -> Applied {
        let endpoint_changed = self.config.base_url != draft.base_url
            || self.config.model != draft.model
            || self.config.api_key != draft.api_key
            || self.config.stream != draft.stream;
        let prompt_changed = self.config.user_name != draft.user_name
            || self.config.agent_name != draft.agent_name
            || self.config.characters_dir != draft.characters_dir;
        let context_limit_changed = self.config.context_limit != draft.context_limit;
        let switched = action == Applied::FreshConversation;
        self.config = draft;

        if action == Applied::RenderOnly {
            let texts = self.texts();
            self.push_message(Role::System, config::summary(&self.config, texts));
            return Applied::RenderOnly;
        }

        self.backend_epoch = self.backend_epoch.wrapping_add(1);
        if endpoint_changed || switched {
            self.context_window = None;
            self.prompt_anchor = None;
            self.recap_failures = 0;
            self.reset_session_metrics();
        } else {
            if prompt_changed {
                self.prompt_anchor = None;
            }
            if context_limit_changed {
                self.recap_failures = 0;
            }
        }
        if switched {
            self.messages.clear();
            self.message_meta.clear();
            self.partials.clear();
            self.queued.clear();
            self.compactions = self.compactions.bumped();
            self.scrollback = 0;
        }
        let texts = self.texts();
        self.push_message(Role::System, config::summary(&self.config, texts));
        action
    }

    /// Record which character directory the F3 screen may read from; `None` takes the
    /// key and its footer hint away. The event loop calls this at startup and on every
    /// committed configuration change, once it has checked the configured path against
    /// the disk — the row keeps its text either way, so a typo stays visible on the
    /// next F2 while the picker stays off.
    pub fn set_characters_dir(&mut self, dir: Option<PathBuf>) {
        self.characters_dir = dir;
    }

    /// Install the `Me` card the scan found, or take it away with `None`. The event loop
    /// calls this beside [`App::set_characters_dir`], so the profile and the name it
    /// carries leave together with the directory they were read from.
    pub fn set_self_card(&mut self, card: Option<Character>) {
        self.self_portrait = card
            .as_ref()
            .and_then(|card| card.art.as_deref())
            .and_then(crate::portrait::Portrait::from_png);
        // The card is kept without its bytes: they have already become the portrait
        // above, and holding them a second time is memory for nothing.
        self.self_card = card.map(|card| Character { art: None, ..card });
    }

    /// The picture the user's own `Me` card was drawn from, `None` when there is no such
    /// card or its art would not decode. The profile and the picture come from the same
    /// file, so they are never out of step.
    #[must_use]
    pub fn self_portrait(&self) -> Option<&crate::portrait::Portrait> {
        self.self_portrait.as_ref()
    }

    /// The directory the event loop scans when the F3 screen opens.
    #[must_use]
    pub fn characters_dir(&self) -> Option<&Path> {
        self.characters_dir.as_deref()
    }

    /// Whether the F3 screen is available: a directory is configured and exists.
    #[must_use]
    pub fn characters_enabled(&self) -> bool {
        self.characters_dir.is_some()
    }

    /// Open the F3 screen over the chat, picking from the cards just scanned.
    pub fn open_characters(&mut self, characters: Vec<Character>) {
        let active = self.character_path().map(Path::to_path_buf);
        self.char_screen = Some(CharScreen::new(characters, active.as_deref()));
    }

    /// The open screen's picking state, `None` while chatting.
    #[must_use]
    pub fn char_screen(&self) -> Option<&CharScreen> {
        self.char_screen.as_ref()
    }

    /// Close the F3 screen without committing anything.
    pub fn close_characters(&mut self) {
        self.char_screen = None;
    }

    pub fn character_move(&mut self, direction: Direction) {
        if let Some(screen) = self.char_screen.as_mut() {
            screen.move_selection(direction);
        }
    }

    /// Step the open screen from a card's scenario list back to the cards.
    pub fn character_back(&mut self) {
        if let Some(screen) = self.char_screen.as_mut() {
            screen.step_back();
        }
    }

    /// Commit the row the caret is on and close the screen. `true` when the persona
    /// changed, so the caller rebuilds the backend for it; a choice repeating what is
    /// already in play changes nothing and says nothing, as an unedited configuration
    /// draft does. A real change opens a fresh conversation: everything the previous
    /// character said is dropped, and any reply it had started is abandoned — with
    /// the partial gone, [`App::is_pending`] silences every late message from those
    /// requests. The notice names the character and the scenario it plays — the
    /// composed prompt stays out of the history, as the API key does. The opening the
    /// choice named then opens the fresh conversation, as the character's own turn
    /// above the user's first line.
    #[cfg(test)]
    pub fn pick_character(&mut self) -> bool {
        match self.prepare_character() {
            CharacterChange::NoChange => false,
            CharacterChange::Fresh(persona) => {
                self.commit_character(persona.map(|persona| *persona));
                true
            }
        }
    }

    /// Resolve Enter on the picker without installing the choice. A fresh choice closes
    /// the screen and returns the candidate persona; the event loop builds the backend
    /// first and calls [`App::commit_character`] only after that succeeds.
    #[must_use]
    pub fn prepare_character(&mut self) -> CharacterChange {
        let picked = match self.char_screen.as_mut() {
            Some(screen) => screen.pick(),
            None => return CharacterChange::NoChange,
        };
        let persona = match picked {
            CharPick::Stepped => return CharacterChange::NoChange,
            CharPick::Clear => None,
            CharPick::Chosen(persona) => Some(persona),
        };
        self.char_screen = None;
        if persona.as_deref() == self.persona.as_ref() {
            CharacterChange::NoChange
        } else {
            CharacterChange::Fresh(persona)
        }
    }

    /// Install a candidate character choice after its backend was built. Opens a fresh
    /// conversation, resets measurements and recap attempts, and seeds the card's
    /// opening when it has one.
    pub fn commit_character(&mut self, persona: Option<Persona>) {
        if persona == self.persona {
            return;
        }
        // Wipe everything the old character produced, replies in flight included;
        // the generation bump drops any recap a budget check was already building
        // from the erased turns.
        self.char_screen = None;
        self.messages.clear();
        self.message_meta.clear();
        self.partials.clear();
        self.queued.clear();
        self.prompt_anchor = None;
        self.compactions = self.compactions.bumped();
        self.scrollback = 0;
        self.recap_failures = 0;
        self.reset_session_metrics();
        let texts = self.texts();
        let user_name = self.user_name().to_string();
        let notice = match &persona {
            None => texts.char_none.to_string(),
            Some(persona) => {
                let char_name = persona.card().name.as_str();
                match persona.scenario.as_deref() {
                    Some(scenario) => lang::fill(
                        texts.char_scenario,
                        &[&char_name, &expand_macros(scenario, char_name, &user_name)],
                    ),
                    None => lang::fill(texts.char_set, &[&char_name]),
                }
            }
        };
        self.persona = persona;
        self.push_message(Role::System, notice);
        // The opening is a turn of the conversation rather than part of the prompt, and
        // it is an agent turn: its actor label resolves from the persona in play, which
        // is why it is pushed only once that persona is installed. A persona with no
        // opening seeds nothing, so a card that writes no opening opens on the user. Its
        // macros expand with the names in force at the moment it is said.
        let opening = self.persona.as_ref().and_then(|persona| {
            persona
                .opening
                .as_ref()
                .map(|opening| expand_macros(opening, &persona.card().name, &user_name))
        });
        if let Some(opening) = opening {
            self.push_message(Role::Agent, opening);
        }
    }

    /// Open the F4 screen over the chat. It needs no scan and no draft: the card it
    /// shows is the one already in play, which the F3 choice committed — so the caller
    /// opens it only where [`App::character_in_play`] says there is one.
    pub fn open_persona(&mut self) {
        self.persona_screen = Some(ScrollScreen::new());
    }

    /// The open screen's scrolling state, `None` while chatting.
    #[must_use]
    pub fn persona_screen(&self) -> Option<&ScrollScreen> {
        self.persona_screen.as_ref()
    }

    /// Close the F4 screen. It changes nothing, so there is nothing to commit and no
    /// notice to leave.
    pub fn close_persona(&mut self) {
        self.persona_screen = None;
    }

    /// Scroll the open F4 screen one display line.
    pub fn persona_scroll_line(&mut self, direction: Direction) {
        self.persona_scroll(direction, 1);
    }

    /// Scroll the open F4 screen a page. The popup fills the history's area, so its
    /// text area is the height the event loop already records, and the page step is the
    /// history's own.
    pub fn persona_scroll_page(&mut self, direction: Direction) {
        let step = usize::from(self.scroll_step());
        self.persona_scroll(direction, step);
    }

    fn persona_scroll(&mut self, direction: Direction, step: usize) {
        if let Some(screen) = self.persona_screen.as_mut() {
            screen.scroll(direction, step);
        }
    }

    /// The open F4 screen back to its first line.
    pub fn persona_home(&mut self) {
        if let Some(screen) = self.persona_screen.as_mut() {
            screen.scroll_top();
        }
    }

    /// Open the F1 help screen over whatever is on screen. It reads a static table, so it
    /// needs no scan, no draft, and no character in play.
    pub fn open_help(&mut self) {
        self.help_screen = Some(ScrollScreen::new());
    }

    /// The open help screen's scrolling state, `None` while it is closed.
    #[must_use]
    pub fn help_screen(&self) -> Option<&ScrollScreen> {
        self.help_screen.as_ref()
    }

    /// Close the F1 screen, leaving whatever was behind it — a popup or the chat — as it
    /// was.
    pub fn close_help(&mut self) {
        self.help_screen = None;
    }

    /// Scroll the open F1 screen one display line.
    pub fn help_scroll_line(&mut self, direction: Direction) {
        self.help_scroll(direction, 1);
    }

    /// Scroll the open F1 screen a page. The popup fills the history's area, so its text
    /// area is the height the event loop already records, and the page step is the
    /// history's own.
    pub fn help_scroll_page(&mut self, direction: Direction) {
        let step = usize::from(self.scroll_step());
        self.help_scroll(direction, step);
    }

    fn help_scroll(&mut self, direction: Direction, step: usize) {
        if let Some(screen) = self.help_screen.as_mut() {
            screen.scroll(direction, step);
        }
    }

    /// The open F1 screen back to its first line.
    pub fn help_home(&mut self) {
        if let Some(screen) = self.help_screen.as_mut() {
            screen.scroll_top();
        }
    }

    /// The persona prompt the agent answers as, its name macros expanded for the user
    /// name in force; `None` when it plays itself. The backend carries it; the
    /// conversation on record does not.
    #[cfg(test)]
    #[must_use]
    pub fn persona(&self) -> Option<String> {
        self.persona_for_config(&self.config)
    }

    /// Compose the persona with a pending config's user name, without installing that
    /// config. This is the candidate prompt used by a transactional F2 rebuild.
    #[cfg(test)]
    #[must_use]
    pub fn persona_for_config(&self, config: &Config) -> Option<String> {
        self.prompt_parts_for_config(config).0
    }

    /// All request prompt parts for a pending config, candidate Me card, and candidate
    /// persona. Building against this snapshot lets a failed rebuild leave installed
    /// state untouched.
    fn prompt_parts_for(
        &self,
        config: &Config,
        card: Option<&Character>,
        persona: Option<&Persona>,
    ) -> (Option<String>, Option<String>, Option<String>) {
        let user_name = card
            .map(|card| card.name.trim())
            .filter(|name| !name.is_empty())
            .unwrap_or(config.user_name.as_str());
        let persona_prompt = persona.map(|persona| persona.prompt_for(user_name));
        let post_history = persona
            .map(|persona| persona.post_history_for(user_name))
            .filter(|text| !text.trim().is_empty());
        let character_name = persona.map(|persona| persona.card().name.as_str());
        let self_profile = card.and_then(|card| {
            let agent = character_name.unwrap_or(config.agent_name.as_str());
            let profile = expand_macros(&card.description, agent, user_name);
            (!profile.trim().is_empty()).then_some(profile)
        });
        (persona_prompt, post_history, self_profile)
    }

    /// All request prompt parts for a pending config and a candidate Me card. Building
    /// against this snapshot lets a failed rebuild leave the installed card untouched.
    #[must_use]
    pub fn prompt_parts_for_card(
        &self,
        config: &Config,
        card: Option<&Character>,
    ) -> (Option<String>, Option<String>, Option<String>) {
        self.prompt_parts_for(config, card, self.persona.as_ref())
    }

    /// All request prompt parts for a pending config and a candidate character choice,
    /// using the installed Me card and the candidate persona before it is committed.
    #[must_use]
    pub fn prompt_parts_for_persona(
        &self,
        config: &Config,
        persona: Option<&Persona>,
    ) -> (Option<String>, Option<String>, Option<String>) {
        self.prompt_parts_for(config, self.self_card.as_ref(), persona)
    }

    /// The current cards with a pending config's names.
    #[must_use]
    pub fn prompt_parts_for_config(
        &self,
        config: &Config,
    ) -> (Option<String>, Option<String>, Option<String>) {
        self.prompt_parts_for_card(config, self.self_card.as_ref())
    }

    /// The card's post-history text, its name macros expanded for the user name in force;
    /// `None` while the agent plays itself or the card wrote nothing but blanks.
    ///
    /// This method is the whole feature's blank gate. `text_field` keeps a card's string
    /// verbatim, so an unwritten field, a `""`, and a whitespace-only one all arrive as
    /// text that expands to something trimmable; none of them may add a line to the
    /// request, so each becomes `None` here and the composed prompt stays byte-identical
    /// to what a card without the field sends.
    #[cfg(test)]
    #[must_use]
    pub fn persona_post_history(&self) -> Option<String> {
        self.persona_post_history_for_config(&self.config)
    }

    /// The post-history candidate for a pending config, with the same blank gate.
    #[cfg(test)]
    #[must_use]
    pub fn persona_post_history_for_config(&self, config: &Config) -> Option<String> {
        self.prompt_parts_for_config(config).1
    }

    /// The name the user's turns are authored by and `{{user}}` expands to: the `Me`
    /// card's name where a scan turned one up, and the name the settings carry
    /// everywhere else.
    ///
    /// This method is the whole ordering decision, so the label on a turn, the prompt,
    /// the post-history text and the picker's rows cannot disagree about who is talking.
    /// A `Me` card with an empty name — or a `.md` one, whose name is its file stem —
    /// still wins, because that is the name the card was filed under; only a card that
    /// names nothing at all falls back, since an unlabelled turn is worse than the
    /// configured name.
    #[must_use]
    pub fn user_name(&self) -> &str {
        self.user_name_for_config(&self.config)
    }

    /// Resolve the user name against either the live or a pending config. A Me card
    /// still outranks both, while the pending row supplies the fallback.
    fn user_name_for_config<'a>(&'a self, config: &'a Config) -> &'a str {
        self.self_card
            .as_ref()
            .map(|card| card.name.trim())
            .filter(|name| !name.is_empty())
            .unwrap_or(config.user_name.as_str())
    }

    /// The profile the `Me` card says the user is: its description, with `{{char}}`
    /// resolved to the card in play and `{{user}}` to the name in force — which is why
    /// it is composed here rather than at scan time, the character in play is not known
    /// then. `None` when no `Me` card was found or it wrote nothing but blanks, the same
    /// blank gate [`App::persona_post_history`] applies, so a card that says nothing
    /// costs the request nothing.
    #[must_use]
    pub fn self_profile(&self) -> Option<String> {
        self.self_profile_for_config(&self.config)
    }

    /// Compose the Me-card profile for a pending config without changing live state.
    #[must_use]
    pub fn self_profile_for_config(&self, config: &Config) -> Option<String> {
        self.prompt_parts_for_config(config).2
    }

    /// The portrait the character in play was drawn from, `None` while the agent plays
    /// itself or plays a character whose card carries no usable art. The prompt and the
    /// picture come from the same choice, so they are never out of step.
    #[must_use]
    pub fn persona_portrait(&self) -> Option<&crate::portrait::Portrait> {
        self.persona.as_ref()?.portrait()
    }

    /// Whether the F4 screen has anything to show: the card the F3 screen committed. The
    /// key and its footer hint follow this, so a screen with nothing in it is never
    /// offered — the way F3 follows [`App::characters_enabled`].
    #[must_use]
    pub fn character_in_play(&self) -> bool {
        self.persona.is_some()
    }

    /// The card the agent answers as, `None` while it plays itself. The F4 screen shows
    /// it; the prompt it composed is what the backend carries, never this.
    #[must_use]
    pub fn persona_card(&self) -> Option<&Character> {
        self.persona.as_ref().map(|persona| persona.card())
    }

    /// The scenario in play, `None` when the card plays its own story.
    #[must_use]
    pub fn persona_scenario(&self) -> Option<&str> {
        self.persona.as_ref()?.scenario.as_deref()
    }

    /// The path of the card in play, which the picker uses as its stable identity.
    /// Display names are not unique, so they cannot select or mark a card safely.
    #[must_use]
    pub fn character_path(&self) -> Option<&Path> {
        self.persona
            .as_ref()
            .map(|persona| persona.card().path.as_path())
    }

    /// The name of the character in play, used for labels and prompt macros.
    #[must_use]
    #[cfg(test)]
    pub fn character_name(&self) -> Option<&str> {
        self.persona
            .as_ref()
            .map(|persona| persona.card().name.as_str())
    }

    /// The name a turn of `role` is authored by: the names the settings carry, with
    /// the character in play standing in for the agent's, and the app's own voice
    /// taken from the language table.
    #[must_use]
    pub fn actor_label(&self, role: Role) -> &str {
        match role {
            Role::User => self.user_name(),
            Role::Agent => self
                .persona
                .as_ref()
                .map_or(self.config.agent_name.as_str(), |persona| {
                    persona.card().name.as_str()
                }),
            Role::System => self.texts().system_label,
            Role::Summary => self.texts().summary_label,
        }
    }

    /// Record the token totals the server reported for a reply, anchoring the budget on
    /// its prompt count; a reply that reported nothing leaves the previous measurement and
    /// the cache readout standing. A zero `prompt_tokens` is no prompt at all — some
    /// servers report a bare `total_tokens` — so it anchors nothing.
    ///
    /// The caller records usage before the reply lands, so the estimate kept with the
    /// measurement is the estimate of exactly the turns that request carried, and the reply
    /// that follows prices as an addition to it.
    pub fn record_usage(&mut self, usage: Option<Usage>) {
        let Some(usage) = usage else { return };
        if usage.prompt_tokens > 0 {
            self.prompt_anchor = Some(PromptAnchor {
                measured: usage.prompt_tokens,
                estimated: estimate_conversation_tokens(&self.messages),
            });
        }
        self.last_usage = Some(usage);
    }

    /// The endpoint's measurement the budget is priced from, when there is one; the event
    /// loop hands it to [`should_compact`] beside the history snapshot it prices.
    #[must_use]
    pub fn prompt_anchor(&self) -> Option<PromptAnchor> {
        self.prompt_anchor
    }

    /// The conversation's expected prompt cost and whether any part of it is still
    /// estimated: the [`prompt_cost`] figure, whose flag is false while turns have been
    /// added since the endpoint measured — which is what the readout's `~` marks.
    #[must_use]
    pub fn budget_tokens(&self) -> (usize, bool) {
        let estimate = estimate_conversation_tokens(&self.messages);
        let measured = self
            .prompt_anchor
            .is_some_and(|anchor| anchor.estimated == estimate);
        (anchored_cost(self.prompt_anchor, estimate), measured)
    }

    /// Lines moved per PageUp/PageDown: half the viewport, never zero.
    #[must_use]
    fn scroll_step(&self) -> u16 {
        (self.viewport_height / 2).max(1)
    }

    /// Move the history view one display line, the step the arrows take — and the wheel,
    /// which a terminal in the alternate screen reports as those same keys. The sentinel
    /// saturates rather than wrapping, and the bottom stops at zero.
    pub fn scroll_line(&mut self, direction: Direction) {
        match direction {
            Direction::Up => self.scrollback = self.scrollback.saturating_add(1),
            Direction::Down => self.scrollback = self.scrollback.saturating_sub(1),
        }
    }

    pub fn scroll_up(&mut self) {
        self.scrollback = self
            .scrollback
            .saturating_add(usize::from(self.scroll_step()));
    }

    pub fn scroll_down(&mut self) {
        self.scrollback = self
            .scrollback
            .saturating_sub(usize::from(self.scroll_step()));
    }

    /// Pull the view as far up as the content allows.
    pub fn scroll_top(&mut self) {
        self.scrollback = usize::MAX;
    }

    /// Pin the view to the newest content.
    pub fn scroll_bottom(&mut self) {
        self.scrollback = 0;
    }

    /// Consume the input buffer and decide whether to quit, send, or do nothing.
    ///
    /// A `quit` command sets the quit flag without recording a message; blank input
    /// (spaces or tabs only) is consumed and ignored; any other input is handed back as
    /// [`Submit::Send`] for the caller to hold until its request dispatches — the user
    /// turn is recorded then, not now, which keeps a queued message out of an earlier
    /// request's history. The view is pinned back to the bottom on send.
    pub fn submit(&mut self) -> Submit {
        let text = mem::take(&mut self.input);
        self.input_caret = 0;
        self.input_caret_input_len = 0;
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Submit::Empty;
        }
        if trimmed == "quit" {
            self.quit = true;
            return Submit::Quit;
        }
        self.scrollback = 0;
        Submit::Send(text)
    }

    /// Conversation history (user, agent, and summary turns only) to send to the agent.
    #[must_use]
    pub fn history(&self) -> Vec<Message> {
        self.messages
            .iter()
            .filter(|message| is_conversation(message.role))
            .cloned()
            .collect()
    }

    /// Replace the first `replaced` conversation entries (user, agent, and summary
    /// turns, in order) with a single [`Role::Summary`] at index 0, and return how
    /// many messages were dropped — interleaved system notices included.
    ///
    /// `replaced` is a count of conversation entries, not a raw index and not a
    /// trailing-turn count: the boundary is fixed when the recap is requested, so a
    /// turn appended while the recap was being produced is kept instead of dropped
    /// unsummarized. In-flight replies are untouched. Zero, or an empty recap, changes
    /// nothing: a summary that says nothing must not erase the turns it stands for.
    pub fn compact(&mut self, summary: String, replaced: usize) -> usize {
        if replaced == 0 || summary.trim().is_empty() {
            return 0;
        }
        let split = conversation_boundary(&self.messages, replaced);
        let summary_order = match self.message_meta.first() {
            Some(meta) => meta.order,
            None => self.allocate_order(),
        };
        let summary_label = self.actor_label(Role::Summary).to_string();
        let removed = self.messages.drain(..split).count();
        self.message_meta.drain(..split);
        self.messages.insert(
            0,
            Message {
                parts: Vec::new(),
                role: Role::Summary,
                content: summary,
            },
        );
        self.message_meta.insert(
            0,
            MessageMeta {
                order: summary_order,
                label: Some(summary_label),
                ..MessageMeta::default()
            },
        );
        // The recap replaced turns the endpoint's measurement counted, so that anchor no
        // longer describes the conversation on record. The cache readout survives: it
        // describes the last request, not the history.
        self.prompt_anchor = None;
        self.compactions = self.compactions.bumped();
        removed
    }

    /// How many compactions have reshaped the history so far.
    #[must_use]
    pub fn compactions(&self) -> RecapGeneration {
        self.compactions
    }

    /// Apply a recap produced from a snapshot taken at `generation` (the value
    /// [`App::compactions`] had then), replacing that snapshot's first `replaced`
    /// entries. Returns how many messages were dropped.
    ///
    /// A recap whose generation is stale is dropped and returns zero: a newer
    /// compaction has already reshaped the history it described, and applying it
    /// would replace messages it never saw.
    pub fn apply_recap(
        &mut self,
        generation: RecapGeneration,
        summary: String,
        replaced: usize,
    ) -> usize {
        if generation != self.compactions {
            return 0;
        }
        self.compact(summary, replaced)
    }
}

/// A conversation entry: a turn or a summary. System notices are status text, not
/// entries — compaction neither counts them as units nor keeps them as one.
#[must_use]
fn is_conversation(role: Role) -> bool {
    matches!(role, Role::User | Role::Agent | Role::Summary)
}

/// Index in `messages` where the `entries`-th conversation entry begins: everything
/// before it, system notices included, is the prefix a recap replaces. A count larger
/// than the entries on record ends the prefix after the last entry, so a trailing
/// status notice stays on record instead of being swept away with the turns.
fn conversation_boundary(messages: &[Message], entries: usize) -> usize {
    let mut seen = 0;
    for (index, message) in messages.iter().enumerate() {
        if !is_conversation(message.role) {
            continue;
        }
        if seen == entries {
            return index;
        }
        seen += 1;
    }
    messages
        .iter()
        .rposition(|message| is_conversation(message.role))
        .map_or(0, |index| index + 1)
}

/// A turn is a user or agent message: the unit compaction counts and keeps.
#[must_use]
fn is_turn(role: Role) -> bool {
    matches!(role, Role::User | Role::Agent)
}

/// Index in `history` where the trailing `keep` turns begin.
///
/// `keep == 0` is the end of the slice; a `keep` larger than the number of turns
/// on record is the start, i.e. nothing would be summarized.
#[must_use]
pub fn keep_split(history: &[Message], keep: usize) -> usize {
    if keep == 0 {
        return history.len();
    }
    let turns: Vec<usize> = history
        .iter()
        .enumerate()
        .filter(|(_, message)| is_turn(message.role))
        .map(|(index, _)| index)
        .collect();
    turns
        .len()
        .checked_sub(keep)
        .map_or(0, |offset| turns[offset])
}

/// Tokens a compaction must leave for the recap it inserts, on top of the kept tail,
/// and so the cap on the recap the endpoint may produce: one request that both frees
/// the budget and spends part of it on its own replacement.
///
/// A recap is a document with fixed sections rather than a sentence, so the room it
/// gets scales with the budget — an eighth of `limit`. The floor is 1024 because a
/// thinking model spends part of the cap on reasoning before it writes anything: below
/// that it can spend the whole cap thinking and return no recap at all, and the sections
/// themselves run several hundred tokens. The ceiling keeps a large budget from letting
/// the recap eat the room the turns kept verbatim are budgeted against.
#[must_use]
pub fn summary_reserve(limit: usize) -> usize {
    (limit / 8).clamp(1024, 2048)
}

/// The per-message allowance in [`estimate_tokens`]; even an empty kept turn costs this.
const MIN_KEPT_TURN_TOKENS: usize = 4;

/// Whether a budget has room for a recap in addition to the turns it keeps.
/// Tiny positive limits disable recap planning rather than asking for a summary
/// whose reserved answer plus even one kept turn cannot fit; the caller uses
/// request-only trimming instead.
#[must_use]
pub fn recap_available(limit: usize) -> bool {
    summary_reserve(limit).saturating_add(MIN_KEPT_TURN_TOKENS) <= limit
}

/// How many trailing turns fit in the `limit` budget.
///
/// Starts at `max_keep`, never more than the turns `history` holds, and drops the
/// oldest kept turn while [`summary_reserve`] plus the kept tail is estimated over
/// `limit`. The newest turn is always kept, so the result is 1 for any history that
/// holds at least one turn.
#[must_use]
pub fn plan_keep(history: &[Message], limit: usize, max_keep: usize) -> usize {
    let turns = history.iter().filter(|m| is_turn(m.role)).count();
    let mut keep = max_keep.min(turns);
    let reserve = summary_reserve(limit);
    while keep > 1 && reserve + estimate_tokens(&history[keep_split(history, keep)..]) > limit {
        keep -= 1;
    }
    keep
}

/// Rough token count for `text`: four ASCII characters per token, and one token per
/// non-ASCII character — a CJK glyph or an emoji is far closer to a token than a
/// quarter of one, so counting it whole keeps a non-Latin budget honest.
#[must_use]
pub(crate) fn estimate_text_tokens(text: &str) -> usize {
    let mut ascii = 0usize;
    let mut other = 0usize;
    for c in text.chars() {
        if c.is_ascii() {
            ascii += 1;
        } else {
            other += 1;
        }
    }
    ascii / 4 + other
}

/// Rough token count for `messages`: [`estimate_text_tokens`] for each content plus a
/// flat four tokens per entry. A heuristic, not the model's tokenizer; it only needs
/// to be stable enough to compare against the `DP_CONTEXT_LIMIT` budget.
#[must_use]
pub fn estimate_tokens(messages: &[Message]) -> usize {
    messages
        .iter()
        .map(|message| estimate_text_tokens(&message.content) + 4)
        .sum()
}

/// The same estimate over [`App::messages`], skipping system notices without cloning
/// the conversation first; this runs on every rendered frame.
fn estimate_conversation_tokens(messages: &[Message]) -> usize {
    messages
        .iter()
        .filter(|message| is_conversation(message.role))
        .map(|message| estimate_text_tokens(&message.content) + 4)
        .sum()
}

/// A prompt the endpoint measured, kept with what [`estimate_conversation_tokens`] said of
/// those same turns at the moment it measured them. The pair lets [`prompt_cost`] price
/// only what was appended since, so the estimator answers for the newest turns alone and
/// never for how the model's tokenizer treats everything older — nor for the persona and
/// the request framing, which never enter [`App::messages`] and so are invisible to any
/// estimate of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PromptAnchor {
    /// `prompt_tokens` as the endpoint counted them: the whole prompt, persona and
    /// framing together.
    measured: usize,
    /// The estimate of those same turns, taken before the reply that request produced
    /// landed, so that reply prices as an addition rather than as already measured.
    estimated: usize,
}

/// Price an already-computed `estimate` against `anchor`: the endpoint's measured prompt
/// plus only the turns added since, or the plain estimate with no measurement.
#[must_use]
fn anchored_cost(anchor: Option<PromptAnchor>, estimate: usize) -> usize {
    match anchor {
        // Turns removed since the measurement (a failed send taken back out of the
        // history) price at the measurement alone: over-counting is the safe direction.
        // A server that reports an absurd count must not overflow the budget.
        Some(anchor) => anchor
            .measured
            .saturating_add(estimate.saturating_sub(anchor.estimated)),
        None => estimate,
    }
}

/// The prompt the next request over `history` is expected to cost: the endpoint's own count
/// plus the estimate of whatever was appended after it. With no anchor — the echo
/// placeholder, a server that omits `usage`, a conversation not sent yet — it is the plain
/// estimate, which counts turns and nothing else.
#[must_use]
pub fn prompt_cost(history: &[Message], anchor: Option<PromptAnchor>) -> usize {
    anchored_cost(anchor, estimate_conversation_tokens(history))
}

/// Rough token count for a streamed reply: the same estimate as
/// [`estimate_tokens`] but WITHOUT the +4-per-entry allowance, because a streamed
/// reply is one continuous span and that constant would distort a short reply's
/// throughput rate.
#[must_use]
pub fn estimate_stream_tokens(text: &str) -> usize {
    estimate_text_tokens(text)
}

/// Compact once the estimated history reaches this percent of the token budget.
const SUMMARIZE_PERCENT: usize = 80;

/// Most user/agent turns kept verbatim when the history is compacted: one exchange, so
/// the reply the user is answering and the user's newest turn survive as written — the
/// only two pieces a recap cannot stand in for, since a summary carries the scene's
/// facts but not its prose — and the recap carries everything older than that. A tail
/// that still would not fit the budget is trimmed further by [`plan_keep`].
pub(crate) const KEEP_RECENT: usize = 2;

/// Whether `history` needs a recap before the next request: its [`prompt_cost`] — the
/// endpoint's own count once it has reported one, the estimate until then — has reached the
/// summarize threshold, or — before the first recap — it only fits the budget by keeping
/// fewer turns than [`KEEP_RECENT`] allows.
///
/// A history whose kept tail is the whole history has nothing to recap, so it is
/// never compacted — the threshold alone would otherwise ask for a recap of no
/// turns. Once the history already starts with a recap, only the threshold fires: a
/// tight tail would otherwise ask for another recap on every following turn.
#[must_use]
pub fn should_compact(history: &[Message], limit: usize, anchor: Option<PromptAnchor>) -> bool {
    if !recap_available(limit) {
        return false;
    }
    let turns = history
        .iter()
        .filter(|message| is_turn(message.role))
        .count();
    let keep = plan_keep(history, limit, KEEP_RECENT);
    if keep >= turns {
        return false;
    }
    // Scaled in u128: a budget near usize::MAX would overflow the percentage
    // multiplication in usize and panic in a debug build.
    let cost = prompt_cost(history, anchor) as u128;
    let budget = limit as u128;
    let reaching_threshold = cost * 100 >= budget * SUMMARIZE_PERCENT as u128;
    let already_recapped = history.iter().any(|message| message.role == Role::Summary);
    reaching_threshold || (!already_recapped && keep < KEEP_RECENT.min(turns))
}

/// A request-only middle trim. `history` is the cloned vector sent to the agent;
/// `omitted` is the count displayed by the marker and the localized notice. The
/// caller's stored `App::messages` is never passed through this function.
pub(crate) struct RequestTrim {
    pub history: Vec<Message>,
    pub omitted: usize,
}

/// Trim the largest turn when the whole request is over `limit` and one middle-trimmed
/// copy can fit. Other turns and the original slice stay untouched. `None` means either
/// no trim is needed, no turn can pay for the reduction, or even the trimmed copy is
/// still over the limit; the event loop uses its existing visible error path then.
pub(crate) fn trim_oversized_request(history: &[Message], limit: usize) -> Option<RequestTrim> {
    let total = estimate_tokens(history);
    if total <= limit {
        return None;
    }
    let mut candidate = None;
    for (index, message) in history.iter().enumerate() {
        if !is_turn(message.role) {
            continue;
        }
        let size = estimate_text_tokens(&message.content);
        if candidate.is_none_or(|(_, best)| size > best) {
            candidate = Some((index, size));
        }
    }
    let (index, size) = candidate?;
    // `total - size` leaves every other turn plus this entry's four-token allowance.
    // Thus this is the content allowance that makes the whole request fit, if possible.
    let allowance = limit.saturating_sub(total.saturating_sub(size));
    let (content, omitted) =
        crate::agent::box_body_with_omission(&history[index].content, allowance);
    if omitted == 0 {
        return None;
    }
    let mut trimmed = history.to_vec();
    trimmed[index].content = content;
    if estimate_tokens(&trimmed) > limit {
        return None;
    }
    Some(RequestTrim {
        history: trimmed,
        omitted,
    })
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use crate::agent::PromptCache;
    use crate::config::{DEFAULT_BASE_URL, Field};

    use super::*;

    /// Test-only adapter for the old state-transition assertions: validate, then model
    /// the event loop's successful candidate build by committing the returned change.
    fn close_config(app: &mut App, apply: bool) -> Applied {
        let change = app.close_config(apply).expect("the test draft is valid");
        if apply {
            app.commit_config(change)
        } else {
            change.action
        }
    }

    /// A history with one message per label, alternating user and agent.
    fn turns(labels: &[&str]) -> Vec<Message> {
        labels
            .iter()
            .enumerate()
            .map(|(index, label)| Message {
                parts: Vec::new(),
                role: if index % 2 == 0 {
                    Role::User
                } else {
                    Role::Agent
                },
                content: (*label).to_string(),
            })
            .collect()
    }

    /// Project the in-flight replies to `(id, text)` so tests can assert on them
    /// without reaching for the clock-stamped `started` field.
    fn partial_pairs(app: &App) -> Vec<(RequestId, String)> {
        app.partials()
            .iter()
            .map(|reply| (reply.id, reply.text.clone()))
            .collect()
    }

    /// Record `text` as the user's turn and register its request the way the event loop
    /// does: held at submit, then dispatched.
    fn send(app: &mut App, id: u64, text: &str) {
        app.input.push_str(text);
        assert_eq!(app.submit(), Submit::Send(text.to_string()));
        app.queue_send(RequestId(id), text.to_string());
        assert_eq!(app.dispatch_next(), Some(RequestId(id)));
    }

    /// The conversation contents on record, in order.
    fn contents(app: &App) -> Vec<String> {
        app.history()
            .into_iter()
            .map(|message| message.content)
            .collect()
    }

    #[test]
    fn submit_empty_records_nothing() {
        let mut app = App::new();
        assert_eq!(app.submit(), Submit::Empty);
        assert!(app.messages.is_empty());
        assert_eq!(app.partials().len(), 0);
    }

    #[test]
    fn a_submitted_message_waits_in_the_queue_until_it_dispatches() {
        let mut app = App::new();
        app.insert_char('h');
        app.insert_char('i');

        assert_eq!(app.submit(), Submit::Send("hi".to_string()));
        assert_eq!(app.input, "");
        assert!(
            app.messages.is_empty(),
            "nothing is recorded until the send dispatches"
        );
        assert!(
            app.queued_turns().next().is_none(),
            "submit only hands the text back"
        );

        app.queue_send(RequestId(0), "hi".to_string());
        assert_eq!(app.queued_turns().collect::<Vec<_>>(), ["hi"]);
        assert_eq!(app.dispatch_next(), Some(RequestId(0)));

        assert_eq!(
            app.messages,
            vec![Message {
                parts: Vec::new(),
                role: Role::User,
                content: "hi".to_string(),
            }]
        );
        assert_eq!(app.partials().len(), 1);
        assert_eq!(app.reply_phase(), Some(ReplyPhase::Waiting));
        assert_eq!(app.dispatch_next(), None, "the queue is empty now");
    }

    #[test]
    fn a_request_never_carries_a_send_queued_after_it() {
        let mut app = App::new();
        app.input.push_str("first");
        assert_eq!(app.submit(), Submit::Send("first".to_string()));
        app.queue_send(RequestId(0), "first".to_string());
        app.input.push_str("second");
        assert_eq!(app.submit(), Submit::Send("second".to_string()));
        app.queue_send(RequestId(1), "second".to_string());
        assert!(
            contents(&app).is_empty(),
            "nothing is on record before it dispatches"
        );

        assert_eq!(app.dispatch_next(), Some(RequestId(0)));
        assert_eq!(
            contents(&app),
            ["first"],
            "the turn queued after this request is not part of it"
        );

        app.finalize(RequestId(0), Ok("answer one".to_string()), None);
        assert_eq!(app.dispatch_next(), Some(RequestId(1)));
        assert_eq!(
            contents(&app),
            ["first", "answer one", "second"],
            "the second turn follows the answer to the first, in submission order"
        );
    }

    #[test]
    fn submit_quit_exits_without_recording() {
        let mut app = App::new();
        app.input.push_str("quit");

        assert_eq!(app.submit(), Submit::Quit);
        assert!(app.quit);
        assert!(app.messages.is_empty());
        assert_eq!(app.partials().len(), 0);
    }

    #[test]
    fn backspace_and_clear_edit_the_input() {
        let mut app = App::new();
        app.input.push_str("abc");
        app.backspace();
        assert_eq!(app.input, "ab");
        app.clear_input();
        assert_eq!(app.input, "");
    }

    #[test]
    fn composer_supports_cursor_paste_and_multiline() {
        let mut app = App::new();
        for c in "ac".chars() {
            app.insert_char(c);
        }
        app.move_input_caret(true);
        app.insert_char('b');
        assert_eq!(app.input, "abc");
        assert_eq!(app.input_caret(), 2);
        app.backspace();
        assert_eq!(app.input, "ac", "Backspace removes before the caret");
        assert_eq!(app.input_caret(), 1);

        app.set_input("a漢b".to_string());
        app.move_input_caret(true);
        app.backspace();
        assert_eq!(app.input, "ab", "caret edits stay on UTF-8 boundaries");
        assert_eq!(app.input_caret(), 1);

        app.clear_input();
        app.paste_input("one\r\ntwo\rthree\n");
        assert_eq!(app.input, "one\ntwo\nthree\n");
        assert_eq!(app.input_caret(), app.input.len());
        app.set_input("line one\nline two".to_string());
        assert_eq!(
            app.submit(),
            Submit::Send("line one\nline two".to_string()),
            "a newline is message content, not a send key"
        );
        assert_eq!(app.input, "");
        assert_eq!(app.input_caret(), 0);

        // Existing fixtures assign the public buffer directly; the next edit must
        // still start at its tail rather than at a stale caret from an earlier draft.
        app.input.push_str("tail");
        app.backspace();
        assert_eq!(app.input, "tai");
    }

    #[test]
    fn history_excludes_system_messages() {
        let mut app = App::new();
        app.push_message(Role::System, "startup note");
        app.push_message(Role::User, "hi");
        app.push_message(Role::Agent, "hello");

        let roles: Vec<Role> = app.history().iter().map(|message| message.role).collect();
        assert_eq!(roles, vec![Role::User, Role::Agent]);
    }

    #[test]
    fn history_includes_summaries_and_still_excludes_system() {
        let mut app = App::new();
        app.push_message(Role::System, "startup note");
        app.push_message(Role::Summary, "earlier recap");
        app.push_message(Role::User, "hi");
        app.push_message(Role::Agent, "hello");

        let roles: Vec<Role> = app.history().iter().map(|message| message.role).collect();
        assert_eq!(roles, vec![Role::Summary, Role::User, Role::Agent]);
    }

    #[test]
    fn estimate_tokens_counts_ascii_by_quarter_and_other_characters_whole() {
        let messages = [
            // 5 ASCII -> 1 + 4
            Message {
                parts: Vec::new(),
                role: Role::User,
                content: "hello".to_string(),
            },
            // 2 ASCII -> 0 + 4
            Message {
                parts: Vec::new(),
                role: Role::Agent,
                content: "hi".to_string(),
            },
            // 4 non-ASCII -> 4 + 4
            Message {
                parts: Vec::new(),
                role: Role::Summary,
                content: "αβγδ".to_string(),
            },
        ];
        assert_eq!(estimate_tokens(&messages), 17);
    }

    #[test]
    fn record_usage_overwrites_only_with_a_reported_measurement() {
        let mut app = App::new();
        app.record_usage(Some(Usage {
            prompt_tokens: 10,
            completion_tokens: 2,
            total_tokens: 12,
            prompt_tokens_details: None,
        }));
        app.record_usage(None);
        assert_eq!(app.budget_tokens(), (10, true));
    }

    #[test]
    fn budget_tokens_prices_the_prompt_plus_the_turns_added_since_it() {
        let mut app = App::new();
        app.push_message(Role::User, "hello");
        app.push_message(Role::System, "not part of the history");
        assert_eq!(app.budget_tokens(), (5, false), "nothing measured yet");

        app.record_usage(Some(Usage {
            prompt_tokens: 40,
            completion_tokens: 8,
            total_tokens: 48,
            prompt_tokens_details: None,
        }));
        assert_eq!(app.budget_tokens(), (40, true));

        app.push_message(Role::Agent, "a nice reply");
        assert_eq!(
            app.budget_tokens(),
            (47, false),
            "only the reply added after the measurement prices as an estimate, and the \
             system notice prices as nothing"
        );
    }

    #[test]
    fn a_reported_prompt_of_zero_anchors_nothing() {
        let mut app = App::new();
        app.push_message(Role::User, "hello");
        app.record_usage(Some(Usage {
            prompt_tokens: 0,
            completion_tokens: 8,
            total_tokens: 8,
            prompt_tokens_details: None,
        }));

        assert_eq!(
            app.budget_tokens(),
            (5, false),
            "a bare total_tokens is not a prompt measurement to price from"
        );
    }

    #[test]
    fn an_absurd_server_count_saturates_instead_of_overflowing() {
        let mut app = App::new();
        app.push_message(Role::User, "hello");
        app.record_usage(Some(Usage {
            prompt_tokens: usize::MAX,
            completion_tokens: 1,
            total_tokens: usize::MAX,
            prompt_tokens_details: None,
        }));
        app.push_message(Role::Agent, "a reply");

        assert_eq!(
            app.budget_tokens(),
            (usize::MAX, false),
            "the measured prompt stands even when the addition would overflow"
        );

        app.settle_reply(usize::MAX, Duration::from_secs(1));
        app.settle_reply(usize::MAX, Duration::from_secs(1));
        assert!(
            app.session_tps().is_some_and(f64::is_finite),
            "the session totals saturate to a finite rate"
        );
    }

    #[test]
    fn prompt_cost_counts_the_measured_prompt_plus_only_the_new_turns() {
        let history = turns(&["q0", "a0", "q1"]);
        let anchor = PromptAnchor {
            measured: 4000,
            estimated: estimate_conversation_tokens(&history[..2]),
        };

        assert_eq!(
            prompt_cost(&history, Some(anchor)),
            4000 + estimate_conversation_tokens(&history[2..]),
            "the estimator answers for the appended turn alone"
        );
        assert_eq!(
            prompt_cost(&history, None),
            estimate_conversation_tokens(&history),
            "without a measurement the turns on record are all that is counted"
        );
    }

    #[test]
    fn a_measured_prompt_crosses_the_threshold_the_estimate_missed() {
        let mut history = vec![Message {
            parts: Vec::new(),
            role: Role::Summary,
            content: "recap".to_string(),
        }];
        history.extend(turns(&["q0", "a0", "q1", "a1"]));
        // What the endpoint counted and chars/4 never can: the code inside the turns, and
        // the persona card riding in front of every request.
        let anchor = PromptAnchor {
            measured: 9000,
            estimated: estimate_conversation_tokens(&history),
        };

        assert!(
            !should_compact(&history, 10_000, None),
            "the estimate alone sees far under the threshold"
        );
        assert!(
            should_compact(&history, 10_000, Some(anchor)),
            "the endpoint's own count of the same turns is past it"
        );
    }

    #[test]
    fn plan_keep_stays_at_the_maximum_when_the_tail_fits() {
        let history = turns(&["q0", "a0", "q1", "a1", "q2", "a2", "q3", "a3"]);
        assert_eq!(plan_keep(&history, 4000, 4), 4);
    }

    #[test]
    fn plan_keep_drops_oldest_kept_turns_until_the_tail_fits() {
        let huge = "x".repeat(1000);
        let history = turns(&["q0", "a0", "q1", &huge, "q2", "a2"]);
        // A budget with room for the recap reserve beside three of the four turns it
        // would keep, and no more.
        let three = summary_reserve(1000) + estimate_tokens(&history[keep_split(&history, 3)..]);

        assert_eq!(plan_keep(&history, three, 4), 3);
        assert_eq!(plan_keep(&history, three - 1, 4), 2);
    }

    #[test]
    fn plan_keep_never_drops_below_the_newest_turn() {
        let huge = "x".repeat(4000);
        let history = turns(&["q0", "a0", "q1", "a1", "q2", &huge]);
        assert_eq!(plan_keep(&history, 200, 4), 1);
    }

    #[test]
    fn plan_keep_cannot_keep_more_turns_than_the_history_holds() {
        let history = turns(&["q0", "a0", "q1"]);
        assert_eq!(plan_keep(&history, 4000, 4), 3);
    }

    #[test]
    fn compact_keeps_the_last_four_turns_behind_a_summary() {
        let mut app = App::new();
        app.push_message(Role::System, "startup note");
        app.push_message(Role::Summary, "older recap");
        for turn in 0..4 {
            app.push_message(Role::User, format!("q{turn}"));
            app.push_message(Role::Agent, format!("a{turn}"));
        }

        assert_eq!(app.compact("recap".to_string(), 5), 6);
        let kept: Vec<(&Role, &str)> = app
            .messages
            .iter()
            .map(|message| (&message.role, message.content.as_str()))
            .collect();
        assert_eq!(
            kept,
            vec![
                (&Role::Summary, "recap"),
                (&Role::User, "q2"),
                (&Role::Agent, "a2"),
                (&Role::User, "q3"),
                (&Role::Agent, "a3"),
            ]
        );
    }

    #[test]
    fn compact_with_zero_replaced_changes_nothing() {
        let mut app = App::new();
        app.push_message(Role::User, "hi");
        app.push_message(Role::Agent, "hello");

        assert_eq!(app.compact("recap".to_string(), 0), 0);
        let roles: Vec<Role> = app.messages.iter().map(|message| message.role).collect();
        assert_eq!(roles, vec![Role::User, Role::Agent]);
    }

    #[test]
    fn compact_with_a_smaller_keep_keeps_exactly_that_many_turns() {
        let mut app = App::new();
        for turn in 0..4 {
            app.push_message(Role::User, format!("q{turn}"));
            app.push_message(Role::Agent, format!("a{turn}"));
        }

        assert_eq!(app.compact("recap".to_string(), 6), 6);
        let kept: Vec<(&Role, &str)> = app
            .messages
            .iter()
            .map(|message| (&message.role, message.content.as_str()))
            .collect();
        assert_eq!(
            kept,
            vec![
                (&Role::Summary, "recap"),
                (&Role::User, "q3"),
                (&Role::Agent, "a3")
            ]
        );
    }

    #[test]
    fn compact_drops_the_measurement_of_the_summarized_turns() {
        let mut app = App::new();
        for turn in 0..4 {
            app.push_message(Role::User, format!("q{turn}"));
            app.push_message(Role::Agent, format!("a{turn}"));
        }
        app.record_usage(Some(Usage {
            prompt_tokens: 400,
            completion_tokens: 20,
            total_tokens: 420,
            prompt_tokens_details: None,
        }));

        assert!(app.compact("recap".to_string(), 6) > 0);
        assert_eq!(
            app.budget_tokens(),
            (13, false),
            "the turns it measured are gone, so only what is left stands estimated"
        );
    }

    #[test]
    fn compact_keeps_the_prompt_cache_readout() {
        let mut app = App::new();
        for turn in 0..4 {
            app.push_message(Role::User, format!("q{turn}"));
            app.push_message(Role::Agent, format!("a{turn}"));
        }
        app.record_usage(Some(Usage {
            prompt_tokens: 400,
            completion_tokens: 20,
            total_tokens: 420,
            prompt_tokens_details: Some(PromptCache { cached_tokens: 100 }),
        }));

        assert!(app.compact("recap".to_string(), 6) > 0);
        assert!(!app.budget_tokens().1, "the recap dropped the prompt");
        assert_eq!(app.prompt_cache(), Some((100, 400)));
    }

    #[test]
    fn compact_keeps_a_turn_that_arrived_after_the_recap_was_requested() {
        let mut app = App::new();
        for turn in 0..4 {
            app.push_message(Role::User, format!("q{turn}"));
            app.push_message(Role::Agent, format!("a{turn}"));
        }
        app.push_message(Role::User, "sent mid-recap");

        assert_eq!(app.compact("recap".to_string(), 6), 6);
        let contents: Vec<&str> = app.messages.iter().map(|m| m.content.as_str()).collect();
        assert_eq!(contents, vec!["recap", "q3", "a3", "sent mid-recap"]);
    }

    #[test]
    fn apply_recap_drops_a_recap_a_newer_compaction_overtook() {
        let mut app = App::new();
        for turn in 0..4 {
            app.push_message(Role::User, format!("q{turn}"));
            app.push_message(Role::Agent, format!("a{turn}"));
        }
        let generation = app.compactions();

        assert!(app.apply_recap(generation, "first".to_string(), 6) > 0);
        assert_eq!(app.apply_recap(generation, "second".to_string(), 6), 0);
        let contents: Vec<&str> = app.messages.iter().map(|m| m.content.as_str()).collect();
        assert_eq!(contents, vec!["first", "q3", "a3"]);
    }

    #[test]
    fn compact_leaves_in_flight_replies_untouched() {
        let mut app = App::new();
        for turn in 0..4 {
            app.push_message(Role::User, format!("q{turn}"));
            app.push_message(Role::Agent, format!("a{turn}"));
        }
        app.begin(RequestId(7), "prompt".to_string());
        app.append_delta(RequestId(7), "streaming");

        assert_eq!(app.compact("recap".to_string(), 4), 4);
        assert_eq!(app.partials().len(), 1);
        assert_eq!(
            partial_pairs(&app),
            vec![(RequestId(7), "streaming".to_string())]
        );
    }

    #[test]
    fn a_reply_that_was_never_begun_leaves_nothing_in_flight() {
        let mut app = App::new();

        app.finalize(RequestId(0), Ok("hi".to_string()), None);

        assert_eq!(app.partials().len(), 0);
        assert_eq!(app.reply_phase(), None);
        assert!(
            app.messages.is_empty(),
            "a finish for a reply that was never begun records nothing"
        );
    }

    #[test]
    fn a_queued_send_waits_again_once_the_reply_ahead_of_it_finishes() {
        let mut app = App::new();
        send(&mut app, 0, "first");
        app.input.push_str("second");
        assert_eq!(app.submit(), Submit::Send("second".to_string()));
        app.queue_send(RequestId(1), "second".to_string());

        assert_eq!(app.reply_phase(), Some(ReplyPhase::Waiting));

        app.append_delta(RequestId(0), "hel");
        assert_eq!(app.reply_phase(), Some(ReplyPhase::Streaming));

        app.finalize(RequestId(0), Ok("hello".to_string()), None);
        assert_eq!(
            app.reply_phase(),
            None,
            "a send waiting to dispatch is not an in-flight reply"
        );
        assert!(
            app.queued_turns().next().is_some(),
            "it is still waiting for its turn"
        );

        assert_eq!(app.dispatch_next(), Some(RequestId(1)));
        assert_eq!(
            app.reply_phase(),
            Some(ReplyPhase::Waiting),
            "and says nothing of itself until it is dispatched"
        );
    }

    #[test]
    fn finalize_moves_partial_into_finalized_messages() {
        let mut app = App::new();
        app.input.push_str("hi");
        app.submit();
        app.begin(RequestId(0), "hi".to_string());
        app.append_delta(RequestId(0), "Hel");
        app.append_delta(RequestId(0), "lo");
        assert_eq!(
            partial_pairs(&app),
            vec![(RequestId(0), "Hello".to_string())]
        );

        app.finalize(RequestId(0), Ok("Hello".to_string()), None);

        assert!(app.partials().is_empty());
        assert_eq!(app.partials().len(), 0);
        assert_eq!(
            app.messages.last(),
            Some(&Message {
                parts: Vec::new(),
                role: Role::Agent,
                content: "Hello".to_string(),
            })
        );
    }

    #[test]
    fn finalize_error_records_a_system_message() {
        let mut app = App::new();
        app.begin(RequestId(0), "prompt".to_string());

        app.finalize(
            RequestId(0),
            Err(AgentError::Response("boom".to_string())),
            None,
        );

        assert!(app.partials().is_empty());
        assert_eq!(app.partials().len(), 0);
        assert_eq!(app.messages.last().unwrap().role, Role::System);
    }

    /// Drive one failed recap through the same path a real request's recap failure takes.
    fn recap_failure(app: &mut App, id: u64) {
        app.begin(RequestId(id), format!("prompt {id}"));
        app.finalize(
            RequestId(id),
            Err(AgentError::Summarize(Box::new(AgentError::EmptySummary))),
            None,
        );
    }

    #[test]
    fn three_failed_recaps_in_a_row_call_the_attempts_off() {
        let mut app = App::new();
        recap_failure(&mut app, 0);
        recap_failure(&mut app, 1);
        assert!(!app.recap_blocked(), "two failures are not yet a verdict");
        recap_failure(&mut app, 2);
        assert!(app.recap_blocked());
    }

    #[test]
    fn a_recap_that_worked_reopens_the_attempts() {
        let mut app = App::new();
        recap_failure(&mut app, 0);
        recap_failure(&mut app, 1);
        app.recap_succeeded();
        recap_failure(&mut app, 2);
        recap_failure(&mut app, 3);
        assert!(!app.recap_blocked());
    }

    #[test]
    fn the_blocked_recap_notice_is_said_once_with_the_numbers() {
        let mut app = App::new();
        app.set_config(Config {
            context_limit: NonZeroUsize::new(8000),
            ..Config::default()
        });
        for id in 0..4 {
            recap_failure(&mut app, id);
        }

        let (prompt, _) = app.budget_tokens();
        let notice = lang::fill(
            app.texts().notice_recap_blocked,
            &[&RECAP_FAILURE_LIMIT, &prompt, &8000usize],
        );
        let said = app
            .messages
            .iter()
            .filter(|message| message.content == notice)
            .count();
        assert_eq!(said, 1, "the verdict is stated once, not on every send");
    }

    #[test]
    fn a_reported_window_pulls_the_budget_down_to_what_the_endpoint_serves() {
        let mut app = App::new();
        app.set_config(Config {
            context_limit: NonZeroUsize::new(200_000),
            ..Config::default()
        });
        assert_eq!(app.effective_limit(), Some(200_000), "no report, no pull");

        app.set_context_window(4096);
        assert_eq!(app.effective_limit(), Some(4096));

        app.set_context_window(500_000);
        assert_eq!(
            app.effective_limit(),
            Some(200_000),
            "the smaller of the two, whichever way round"
        );
    }

    #[test]
    fn an_unlimited_context_stays_unlimited_when_a_window_is_reported() {
        let mut app = App::new();
        app.set_context_window(4096);
        assert_eq!(app.effective_limit(), None);
    }

    #[test]
    fn committing_new_settings_reopens_the_attempts_and_forgets_the_window() {
        let mut app = App::new();
        app.set_context_window(4096);
        for id in 0..3 {
            recap_failure(&mut app, id);
        }
        assert!(app.recap_blocked());

        app.open_config();
        app.config_insert('9');
        assert_eq!(close_config(&mut app, true), Applied::Reconfigured);

        assert!(
            !app.recap_blocked(),
            "the notice's remedy was taken, so the summarizer gets another chance"
        );
        assert_eq!(
            app.context_window(),
            None,
            "a different endpoint has not been measured yet"
        );
    }

    #[test]
    fn history_excludes_partials() {
        let mut app = App::new();
        app.push_message(Role::User, "question");
        app.begin(RequestId(1), "question".to_string());
        app.append_delta(RequestId(1), "still streaming");

        let history = app.history();
        let contents: Vec<&str> = history.iter().map(|m| m.content.as_str()).collect();
        assert_eq!(contents, vec!["question"]);
    }

    #[test]
    fn interleaved_ids_route_independently() {
        let mut app = App::new();
        app.begin(RequestId(1), "prompt".to_string());
        app.begin(RequestId(2), "prompt".to_string());
        app.append_delta(RequestId(1), "a");
        app.append_delta(RequestId(2), "b");
        app.append_delta(RequestId(1), "c");
        assert_eq!(
            partial_pairs(&app),
            vec![
                (RequestId(1), "ac".to_string()),
                (RequestId(2), "b".to_string())
            ]
        );

        app.finalize(RequestId(1), Ok("ac".to_string()), None);
        assert_eq!(partial_pairs(&app), vec![(RequestId(2), "b".to_string())]);
    }

    #[test]
    fn scroll_line_moves_one_line_each_way() {
        let mut app = App::new();
        app.set_viewport_height(21);

        app.scroll_line(Direction::Up);
        assert_eq!(app.scrollback(), 1, "a line, not a page");
        app.scroll_line(Direction::Up);
        assert_eq!(app.scrollback(), 2);
        app.scroll_line(Direction::Down);
        assert_eq!(app.scrollback(), 1);
        app.scroll_line(Direction::Down);
        assert_eq!(app.scrollback(), 0, "the bottom stops it");
    }

    #[test]
    fn scroll_line_saturates_at_the_top_sentinel() {
        let mut app = App::new();

        app.scroll_top();
        app.scroll_line(Direction::Up);
        assert_eq!(app.scrollback(), usize::MAX);
    }

    #[test]
    fn scroll_up_steps_by_half_the_viewport() {
        let mut app = App::new();
        app.set_viewport_height(21);

        app.scroll_up();
        assert_eq!(app.scrollback(), 10);
    }

    #[test]
    fn scroll_up_saturates_at_max() {
        let mut app = App::new();
        app.set_viewport_height(21);

        app.scroll_top();
        app.scroll_up();
        assert_eq!(app.scrollback(), usize::MAX);
    }

    #[test]
    fn scroll_down_floors_at_zero() {
        let mut app = App::new();
        app.set_viewport_height(21);

        app.scroll_down();
        assert_eq!(app.scrollback(), 0);
    }

    #[test]
    fn scroll_top_then_down_steps_back_from_the_sentinel() {
        let mut app = App::new();
        app.set_viewport_height(21);

        app.scroll_top();
        app.scroll_down();
        assert_eq!(app.scrollback(), usize::MAX - 10);
    }

    #[test]
    fn sending_resets_scrollback_but_clearing_input_does_not() {
        let mut app = App::new();
        app.set_viewport_height(21);
        app.scroll_top();

        app.clear_input();
        assert_eq!(app.scrollback(), usize::MAX);

        app.input.push_str("hi");
        assert_eq!(app.submit(), Submit::Send("hi".to_string()));
        assert_eq!(app.scrollback(), 0);
    }

    #[test]
    fn live_throughput_is_none_before_the_first_delta() {
        let mut app = App::new();
        app.begin(RequestId(0), "prompt".to_string());
        assert_eq!(app.live_throughput(Instant::now()), None);
    }

    #[test]
    fn live_throughput_measures_from_the_first_delta() {
        let mut app = App::new();
        app.begin(RequestId(0), "prompt".to_string());
        let before = Instant::now();
        app.append_delta(RequestId(0), "abcdefgh"); // 8 chars -> 2 tokens

        // Recover the exact start instant the reply stamped: probe at an instant a
        // safe margin after it, then subtract the span that probe reports.
        let probe = before + Duration::from_secs(1);
        let (_, span) = app.live_throughput(probe).expect("a started reply");
        let started = probe - span;

        let (tokens, span) = app
            .live_throughput(started + Duration::from_secs(2))
            .expect("a started reply");
        assert_eq!(tokens, 2);
        assert_eq!(span, Duration::from_secs(2));
    }

    #[test]
    fn live_throughput_withholds_a_rate_inside_the_minimum_window() {
        let mut app = App::new();
        app.begin(RequestId(0), "prompt".to_string());
        let before = Instant::now();
        app.append_delta(RequestId(0), "abcdefgh");
        let probe = before + Duration::from_secs(2);
        let (_, span) = app.live_throughput(probe).expect("a started reply");
        let started = probe - span;

        assert_eq!(
            app.live_throughput(started + Duration::from_millis(499)),
            None
        );
        assert!(
            app.live_throughput(started + Duration::from_millis(500))
                .is_some()
        );
    }

    #[test]
    fn settle_reply_folds_replies_into_the_session_average() {
        let mut app = App::new();
        app.settle_reply(30, Duration::from_secs(3)); // 10 tok/s
        app.settle_reply(40, Duration::from_secs(2)); // 20 tok/s
        // 70 tokens over 5s = 14 tok/s; the last reply alone ran at 20.
        assert_eq!(app.session_tps(), Some(14.0));
        assert_eq!(app.last_tps(), Some(20.0));
    }

    #[test]
    fn settle_reply_keeps_a_zero_span_finite() {
        let mut app = App::new();
        app.settle_reply(4, Duration::ZERO);
        assert!(app.last_tps().expect("a settled reply").is_finite());
    }

    #[test]
    fn settle_span_prefers_the_streamed_window_when_it_is_long_enough() {
        let now = Instant::now();
        assert_eq!(
            settle_span(
                now - Duration::from_secs(5),
                now - Duration::from_secs(2),
                now
            ),
            Some(Duration::from_secs(2))
        );
    }

    #[test]
    fn settle_span_falls_back_to_the_request_span_for_a_burst() {
        let now = Instant::now();
        assert_eq!(
            settle_span(
                now - Duration::from_secs(4),
                now - Duration::from_micros(5),
                now
            ),
            Some(Duration::from_secs(4))
        );
    }

    #[test]
    fn settle_span_withholds_a_rate_when_no_span_is_meaningful() {
        let now = Instant::now();
        assert_eq!(
            settle_span(
                now - Duration::from_micros(10),
                now - Duration::from_micros(5),
                now
            ),
            None
        );
    }

    #[test]
    fn cancel_keeps_the_streamed_text_and_releases_the_slot() {
        let mut app = App::new();
        app.begin(RequestId(0), "prompt".to_string());
        app.append_delta(RequestId(0), "half an answer");

        app.cancel(RequestId(0));

        assert_eq!(app.partials().len(), 0);
        assert!(app.partials().is_empty());
        let roles: Vec<Role> = app.messages.iter().map(|message| message.role).collect();
        assert_eq!(roles, vec![Role::Agent, Role::System]);
        assert_eq!(app.messages[1].content, "reply canceled");
        assert_eq!(app.session_tps(), None);
    }

    #[test]
    fn cancel_ignores_an_unknown_id() {
        let mut app = App::new();
        app.begin(RequestId(0), "prompt".to_string());

        app.cancel(RequestId(7));

        assert_eq!(
            app.partials().len(),
            1,
            "the reply that was begun stays begun"
        );
        assert!(app.messages.is_empty());
    }

    #[test]
    fn finalize_ignores_a_duplicate_finish() {
        let mut app = App::new();
        app.begin(RequestId(0), "prompt".to_string());
        app.begin(RequestId(1), "prompt".to_string());

        app.finalize(RequestId(0), Ok("hello".to_string()), None);
        assert_eq!(app.partials().len(), 1);
        let turns = app.messages.len();

        app.finalize(RequestId(0), Ok("hello".to_string()), None);
        assert_eq!(
            app.partials().len(),
            1,
            "a duplicate must not release another reply's slot"
        );
        assert_eq!(app.messages.len(), turns, "nor add another turn");
    }

    #[test]
    fn compact_refuses_an_empty_recap() {
        let mut app = App::new();
        app.push_message(Role::User, "hi");
        app.push_message(Role::Agent, "hello");

        assert_eq!(app.compact("   ".to_string(), 2), 0);
        let contents: Vec<&str> = app.messages.iter().map(|m| m.content.as_str()).collect();
        assert_eq!(contents, vec!["hi", "hello"]);
    }

    #[test]
    fn a_recap_that_keeps_the_tail_tight_does_not_recur_on_every_turn() {
        let fat = "x".repeat(160);
        let mut history = vec![Message {
            parts: Vec::new(),
            role: Role::Summary,
            content: "recap".to_string(),
        }];
        history.extend(turns(&[&fat, &fat, &fat, &fat]));

        assert!(plan_keep(&history, 1028, KEEP_RECENT) < KEEP_RECENT);
        assert!(
            !should_compact(&history, 1028, None),
            "the first recap already exists; only the threshold may fire again"
        );

        let without_recap = turns(&[&fat, &fat, &fat, &fat]);
        assert!(
            should_compact(&without_recap, 1028, None),
            "before any recap, the tight tail still asks for one"
        );
    }

    #[test]
    fn finalize_folds_a_measured_reply_into_the_averages() {
        let mut app = App::new();
        let now = Instant::now();
        // A reply that streamed for two seconds: the measured window is real.
        app.partials.push(Reply {
            id: RequestId(0),
            text: "hello".to_string(),
            order: 0,
            prompt: "prompt".to_string(),
            begun: now - Duration::from_secs(5),
            started: Some(now - Duration::from_secs(2)),
        });

        app.finalize(RequestId(0), Ok("hello".to_string()), Some(12));

        assert!(app.session_tps().is_some());
        assert!(app.last_tps().is_some());
    }

    #[test]
    fn finalize_times_a_one_shot_reply_from_its_request() {
        let mut app = App::new();
        let now = Instant::now();
        // The whole text arrived as one delta microseconds ago; the request has been
        // running for five seconds, so that is the span the rate must use.
        app.partials.push(Reply {
            id: RequestId(0),
            text: "abcdefgh".to_string(),
            order: 0,
            prompt: "prompt".to_string(),
            begun: now - Duration::from_secs(5),
            started: Some(now - Duration::from_micros(10)),
        });

        app.finalize(RequestId(0), Ok("abcdefgh".to_string()), Some(10));

        let tps = app.last_tps().expect("a timed reply");
        assert!((tps - 2.0).abs() < 0.05, "10 tokens over ~5s, got {tps}");
    }

    #[test]
    fn an_empty_reply_prices_nothing_into_the_averages() {
        let mut app = App::new();
        let now = Instant::now();
        app.partials.push(Reply {
            id: RequestId(0),
            text: String::new(),
            order: 0,
            prompt: "prompt".to_string(),
            begun: now - Duration::from_secs(5),
            started: Some(now - Duration::from_secs(2)),
        });

        app.finalize(RequestId(0), Ok(String::new()), Some(0));

        assert_eq!(
            app.messages.last().map(|message| message.role),
            Some(Role::System)
        );
        assert_eq!(app.session_tps(), None, "a notice is not a timed reply");
        assert_eq!(app.last_tps(), None);
    }

    #[test]
    fn finalize_leaves_averages_empty_for_unknown_or_failed_replies() {
        let mut app = App::new();
        app.begin(RequestId(0), "prompt".to_string());
        app.append_delta(RequestId(0), "hello");

        app.finalize(RequestId(99), Ok("hello".to_string()), Some(12));
        assert_eq!(app.session_tps(), None, "no such partial, no measurement");

        app.finalize(
            RequestId(0),
            Err(AgentError::Response("boom".to_string())),
            Some(12),
        );
        assert_eq!(app.session_tps(), None);
    }

    #[test]
    fn prompt_cache_reads_the_reported_cache_detail() {
        let mut app = App::new();
        app.record_usage(Some(Usage {
            prompt_tokens: 31,
            completion_tokens: 12,
            total_tokens: 43,
            prompt_tokens_details: Some(PromptCache { cached_tokens: 24 }),
        }));
        assert_eq!(app.prompt_cache(), Some((24, 31)));

        app.record_usage(Some(Usage {
            prompt_tokens: 31,
            completion_tokens: 12,
            total_tokens: 43,
            prompt_tokens_details: None,
        }));
        assert_eq!(app.prompt_cache(), None);
    }

    #[test]
    fn whitespace_only_reply_is_empty_reply() {
        let mut app = App::new();
        send(&mut app, 0, "hello there");
        app.append_delta(RequestId(0), "   ");

        app.finalize(RequestId(0), Ok("   ".to_string()), None);

        assert_eq!(app.input, "hello there");
        assert!(app.history().is_empty(), "the whitespace turn is undone");
        assert!(
            !app.messages
                .iter()
                .any(|message| message.role == Role::Agent),
            "whitespace is not a successful agent turn"
        );
        assert!(last_notice(&app).contains("empty reply"));

        // The predicate does not trim a real answer: its internal whitespace and its
        // original leading/trailing bytes survive finalization.
        let mut valid = App::new();
        send(&mut valid, 0, "prompt");
        let content = "  hello  world  ";
        valid.append_delta(RequestId(0), content);
        valid.finalize(RequestId(0), Ok(content.to_string()), None);
        assert_eq!(
            valid
                .messages
                .last()
                .map(|message| message.content.as_str()),
            Some(content)
        );
    }

    #[test]
    fn an_empty_reply_puts_the_prompt_back_in_the_input() {
        let mut app = App::new();
        send(&mut app, 0, "hello there");

        app.finalize(RequestId(0), Ok(String::new()), None);

        assert_eq!(app.input, "hello there");
        assert!(app.history().is_empty(), "the user turn is undone");
        assert!(
            !app.messages
                .iter()
                .any(|message| message.role == Role::Agent),
            "never an empty agent turn"
        );
        let notice = last_notice(&app);
        assert!(notice.contains("empty reply"), "{notice}");
        assert!(notice.contains("Enter to try again"), "{notice}");
    }

    #[test]
    fn finalize_keeps_the_text_streamed_before_an_error() {
        let mut app = App::new();
        app.begin(RequestId(0), "prompt".to_string());
        app.append_delta(RequestId(0), "half an answer");

        app.finalize(
            RequestId(0),
            Err(AgentError::Response("boom".to_string())),
            None,
        );

        let roles: Vec<Role> = app.messages.iter().map(|m| m.role).collect();
        assert_eq!(roles, vec![Role::Agent, Role::System]);
        assert_eq!(app.messages[0].content, "half an answer");
        assert_eq!(app.session_tps(), None);
    }

    /// The user turns on record, in order.
    fn user_turns(app: &App) -> Vec<String> {
        app.history()
            .iter()
            .filter(|message| message.role == Role::User)
            .map(|message| message.content.clone())
            .collect()
    }

    /// The text of the last message, which these tests require to be a notice.
    fn last_notice(app: &App) -> String {
        let notice = app.messages.last().expect("a notice");
        assert_eq!(notice.role, Role::System);
        notice.content.clone()
    }

    #[test]
    fn failed_reply_with_nothing_streamed_puts_the_prompt_back_in_the_input() {
        let mut app = App::new();
        send(&mut app, 0, "hello there");
        app.finalize(
            RequestId(0),
            Err(AgentError::Response("boom".to_string())),
            None,
        );

        assert_eq!(app.input, "hello there");
        assert!(app.history().is_empty(), "the user turn is undone");
        let notice = last_notice(&app);
        assert!(notice.contains("boom"), "{notice}");
        assert!(notice.contains("Enter to try again"), "{notice}");
    }

    #[test]
    fn failed_reply_keeps_a_turn_whose_partial_streamed_text() {
        let mut app = App::new();
        send(&mut app, 0, "hello there");
        app.append_delta(RequestId(0), "some of an answer");

        app.finalize(
            RequestId(0),
            Err(AgentError::Response("boom".to_string())),
            None,
        );

        assert_eq!(app.input, "", "nothing goes back to the input line");
        assert_eq!(user_turns(&app), vec!["hello there"]);
        let kept: Vec<(&Role, &str)> = app
            .messages
            .iter()
            .map(|message| (&message.role, message.content.as_str()))
            .collect();
        assert_eq!(kept.len(), 3, "the turn, the partial, the notice");
        assert_eq!(
            kept[..2],
            [
                (&Role::User, "hello there"),
                (&Role::Agent, "some of an answer"),
            ]
        );
        let notice = last_notice(&app);
        assert!(notice.contains("boom"), "{notice}");
        assert!(
            !notice.contains("kept in the history"),
            "the text that arrived is what the notice follows: {notice}"
        );
    }

    #[test]
    fn failed_reply_leaves_the_turn_when_the_input_already_holds_text() {
        let mut app = App::new();
        send(&mut app, 0, "hello there");
        app.input.push_str("a draft typed while it ran");

        app.finalize(
            RequestId(0),
            Err(AgentError::Response("boom".to_string())),
            None,
        );

        assert_eq!(app.input, "a draft typed while it ran");
        assert_eq!(user_turns(&app), vec!["hello there"]);
        let notice = last_notice(&app);
        assert!(notice.contains("boom"), "{notice}");
        assert!(notice.contains("message kept in the history"), "{notice}");
    }

    #[test]
    fn failed_reply_leaves_the_turn_while_another_send_is_queued() {
        let mut app = App::new();
        send(&mut app, 0, "first");
        app.input.push_str("second");
        assert_eq!(app.submit(), Submit::Send("second".to_string()));
        app.queue_send(RequestId(1), "second".to_string());

        app.finalize(
            RequestId(0),
            Err(AgentError::Response("boom".to_string())),
            None,
        );

        assert_eq!(app.input, "");
        assert_eq!(
            user_turns(&app),
            vec!["first"],
            "the queued turn is not on record yet"
        );
        assert!(
            app.queued_turns().next().is_some(),
            "and it is still waiting its turn"
        );
        let notice = last_notice(&app);
        assert!(notice.contains("boom"), "{notice}");
        assert!(notice.contains("message kept in the history"), "{notice}");
    }

    #[test]
    fn failed_reply_undoes_only_the_newest_of_two_identical_turns() {
        let mut app = App::new();
        send(&mut app, 0, "again");
        app.finalize(RequestId(0), Ok("an answer".to_string()), None);

        send(&mut app, 1, "again");
        app.finalize(
            RequestId(1),
            Err(AgentError::Response("boom".to_string())),
            None,
        );

        assert_eq!(
            user_turns(&app).len(),
            1,
            "only the failed send's turn goes"
        );
        assert_eq!(user_turns(&app), vec!["again"]);
        assert_eq!(app.input, "again");
    }

    #[test]
    fn should_compact_fires_at_the_eighty_percent_threshold() {
        let fat = "x".repeat(3200);
        let history = turns(&[&fat, &fat, &fat, &fat, &fat, &fat, &fat, &fat]);
        let estimate = estimate_tokens(&history);

        assert!(!should_compact(&history, estimate * 100 / 80 + 1, None));
        assert!(should_compact(&history, estimate * 100 / 80, None));
    }

    #[test]
    fn should_compact_fires_when_the_kept_tail_does_not_fit() {
        let fat = "x".repeat(360);
        let history = turns(&["q0", "a0", "q1", "a1", &fat, &fat, &fat, &fat]);
        // Just above the recap reserve plus one kept turn, so the tail clause fires.
        let limit = 1028;

        assert!(plan_keep(&history, limit, KEEP_RECENT) < KEEP_RECENT);
        assert!(should_compact(&history, limit, None));
    }

    #[test]
    fn should_compact_does_not_overflow_at_a_huge_budget() {
        let history = turns(&["q0", "a0", "q1", "a1", "q2", "a2"]);
        assert!(!should_compact(&history, usize::MAX, None));
    }

    #[test]
    fn should_compact_leaves_a_history_whose_tail_is_the_whole_history_alone() {
        // No longer than the kept tail, so the tail is the whole history.
        let fat = "x".repeat(16384);
        let history = turns(&[&fat, &fat]);
        let estimate = estimate_tokens(&history);
        // Past the threshold, but with room for the recap reserve beside both turns,
        // so nothing older than the kept tail is left.
        let limit = estimate * 100 / SUMMARIZE_PERCENT;

        assert!(summary_reserve(limit) + estimate <= limit);
        assert!(estimate * 100 >= limit * SUMMARIZE_PERCENT);
        assert!(!should_compact(&history, limit, None));
    }

    #[test]
    fn summary_reserve_grows_with_the_budget_between_its_bounds() {
        assert_eq!(summary_reserve(0), 1024);
        assert_eq!(summary_reserve(4000), 1024);
        assert_eq!(summary_reserve(12_000), 1500);
        assert_eq!(summary_reserve(128_000), 2048);
    }

    #[test]
    fn context_budget_follows_the_settings() {
        let mut app = App::new();
        assert_eq!(app.context_limit(), None);

        app.set_config(Config {
            context_limit: NonZeroUsize::new(8000),
            ..Config::default()
        });
        assert_eq!(app.context_limit(), Some(8000));
    }

    #[test]
    fn actor_labels_start_as_you_and_persona() {
        let app = App::new();
        assert_eq!(app.actor_label(Role::User), "You");
        assert_eq!(app.actor_label(Role::Agent), "Persona");
        assert_eq!(app.actor_label(Role::System), "system");
        assert_eq!(app.actor_label(Role::Summary), "summary");
    }

    #[test]
    fn configured_names_become_the_actor_labels() {
        let mut app = App::new();
        app.set_config(Config {
            user_name: "Efren".to_string(),
            agent_name: "Aria".to_string(),
            ..Config::default()
        });

        assert_eq!(app.actor_label(Role::User), "Efren");
        assert_eq!(app.actor_label(Role::Agent), "Aria");
    }

    #[test]
    fn a_character_stands_in_for_the_configured_agent_name() {
        let mut app = App::new();
        app.set_config(Config {
            agent_name: "Aria".to_string(),
            ..Config::default()
        });
        app.open_characters(cards());
        app.character_move(Direction::Down);
        assert!(
            !app.pick_character(),
            "Lone offers a scenario, so the picker asks first"
        );
        assert!(app.pick_character(), "(none) commits Lone");

        assert_eq!(app.actor_label(Role::Agent), "Lone");
        assert_eq!(
            app.actor_label(Role::User),
            "You",
            "the user's name is not the character's"
        );

        app.open_characters(cards());
        app.character_move(Direction::Up);
        assert!(app.pick_character(), "(none)");
        assert_eq!(app.actor_label(Role::Agent), "Aria");
    }

    #[test]
    fn historical_turns_keep_the_actor_label_from_commit_time() {
        let mut app = App::new();
        app.set_config(Config {
            user_name: "Before".to_string(),
            agent_name: "Old".to_string(),
            ..Config::default()
        });
        app.push_message(Role::User, "question");
        app.push_message(Role::Agent, "answer");
        assert_eq!(app.message_metadata()[0].label.as_deref(), Some("Before"));
        assert_eq!(app.message_metadata()[1].label.as_deref(), Some("Old"));
        let wire = app.history();

        app.set_config(Config {
            user_name: "After".to_string(),
            agent_name: "New".to_string(),
            ..Config::default()
        });
        assert_eq!(app.actor_label(Role::User), "After");
        assert_eq!(app.actor_label(Role::Agent), "New");
        assert_eq!(
            app.message_metadata()[0].label.as_deref(),
            Some("Before"),
            "renaming an actor does not rewrite an earlier turn"
        );
        assert_eq!(app.message_metadata()[1].label.as_deref(), Some("Old"));
        assert_eq!(app.history(), wire, "labels never enter the wire messages");
    }

    #[test]
    fn opening_the_screen_drafts_the_settings_in_force() {
        let mut app = App::new();
        app.set_config(Config {
            model: "qwen3".to_string(),
            ..Config::default()
        });

        app.open_config();
        let screen = app.config_screen().expect("the screen is open");
        assert_eq!(screen.draft().model, "qwen3");
    }

    #[test]
    fn applying_the_draft_replaces_the_settings_and_says_so() {
        let mut app = App::new();
        app.open_config();
        for _ in 0..DEFAULT_BASE_URL.len() {
            app.config_backspace();
        }
        for c in "http://localhost:11434/v1".chars() {
            app.config_insert(c);
        }

        assert_eq!(close_config(&mut app, true), Applied::Reconfigured);
        assert_eq!(app.config().base_url, "http://localhost:11434/v1");
        assert!(app.config_screen().is_none());
        let notice = app.messages.last().expect("a notice");
        assert_eq!(notice.role, Role::System);
        assert!(notice.content.contains("http://localhost:11434/v1"));
    }

    #[test]
    fn cancelling_the_screen_drops_the_draft() {
        let mut app = App::new();
        app.open_config();
        app.config_insert('x');

        assert_eq!(close_config(&mut app, false), Applied::Unchanged);
        assert_eq!(app.config().base_url, DEFAULT_BASE_URL);
        assert!(app.messages.is_empty());
    }

    #[test]
    fn applying_an_unedited_draft_changes_nothing() {
        let mut app = App::new();
        app.open_config();

        assert_eq!(close_config(&mut app, true), Applied::Unchanged);
        assert_eq!(app.config().base_url, DEFAULT_BASE_URL);
        assert!(app.messages.is_empty());
    }

    #[test]
    fn screen_edits_move_the_caret_not_the_chat_input() {
        let mut app = App::new();
        app.config_move(Direction::Down);
        app.config_insert('h');
        app.config_backspace();
        app.config_arrow(true);
        assert_eq!(app.input, "");
        assert!(app.config().stream, "no screen is open to edit");

        app.open_config();
        app.config_insert('h');
        assert_eq!(app.input, "");
        let screen = app.config_screen().expect("the screen is open");
        assert_eq!(screen.selected(), 0);
        assert_eq!(screen.draft().base_url, format!("{DEFAULT_BASE_URL}h"));
    }

    #[test]
    fn the_stream_toggle_moves_only_when_its_row_is_selected() {
        let mut app = App::new();
        app.open_config();
        let stream_row = config::Field::ORDER
            .iter()
            .position(|field| *field == config::Field::Stream)
            .expect("the stream field is a row");
        for _ in 0..stream_row {
            app.config_move(Direction::Down);
        }
        app.config_arrow(true);

        assert_eq!(close_config(&mut app, true), Applied::Reconfigured);
        assert!(!app.config().stream);
    }

    #[test]
    fn a_language_switch_opens_a_fresh_conversation_in_the_new_language() {
        let mut app = App::new();
        app.push_message(Role::User, "an English turn");
        app.open_config();
        let language_row = config::Field::ORDER
            .iter()
            .position(|field| *field == config::Field::Language)
            .expect("the language field is a row");
        for _ in 0..language_row {
            app.config_move(Direction::Down);
        }
        app.config_arrow(false);
        app.config_arrow(false);

        assert_eq!(close_config(&mut app, true), Applied::FreshConversation);
        assert_eq!(app.config().language, lang::Lang::EsMx);
        assert_eq!(
            app.messages.len(),
            1,
            "the old conversation is gone, only the notice remains"
        );
        let notice = app.messages.last().expect("the summary notice");
        assert_eq!(notice.role, Role::System);
        assert!(
            notice.content.contains("idioma es-MX"),
            "the notice speaks the new language: {}",
            notice.content
        );
        assert_eq!(app.actor_label(Role::System), "sistema");
    }

    #[test]
    fn a_language_row_settling_on_the_same_language_reconfigures_no_fresh() {
        let mut app = App::new();
        app.push_message(Role::User, "keep me");
        app.open_config();
        // auto and en-US speak the same table, so committing that switch keeps
        // the conversation: it only changes the row's token.
        app.config_move(Direction::Up);
        let language_row = config::Field::ORDER
            .iter()
            .position(|field| *field == config::Field::Language)
            .expect("the language field is a row");
        for _ in 0..language_row {
            app.config_move(Direction::Down);
        }
        app.config_arrow(false);

        assert_eq!(close_config(&mut app, true), Applied::Reconfigured);
        assert_eq!(app.config().language, lang::Lang::EnUs);
        assert_eq!(app.messages.len(), 2, "the turn is still on record");
    }

    #[test]
    fn transport_and_portrait_change_rebuilds_and_keeps_measurements() {
        let mut app = App::new();
        app.set_context_window(4096);
        app.record_usage(Some(Usage {
            prompt_tokens: 10,
            completion_tokens: 1,
            total_tokens: 11,
            prompt_tokens_details: None,
        }));
        let anchor = app.prompt_anchor();
        let epoch = app.backend_epoch();
        app.open_config();
        let portrait_row = Field::ORDER
            .iter()
            .position(|field| *field == Field::Portrait)
            .expect("portrait row");
        for _ in 0..portrait_row {
            app.config_move(Direction::Down);
        }
        app.config_arrow(false);
        let retry_row = Field::ORDER
            .iter()
            .position(|field| *field == Field::RetryPolicy)
            .expect("retry row");
        for _ in 0..(retry_row - portrait_row) {
            app.config_move(Direction::Down);
        }
        app.config_arrow(false);

        let change = app.close_config(true).expect("the combined draft is valid");
        assert_eq!(
            change.action,
            Applied::Reconfigured,
            "a transport change beside a portrait change still needs a backend rebuild"
        );
        app.commit_config(change);
        assert_eq!(app.config().portrait, crate::config::PortraitMode::Blocks);
        assert_eq!(
            app.config().retry_policy,
            crate::config::RetryPolicy::Bounded
        );
        assert_ne!(app.backend_epoch(), epoch);
        assert_eq!(
            app.prompt_anchor(),
            anchor,
            "transport-only keeps the anchor"
        );
        assert_eq!(app.context_window(), Some(4096));
        assert_eq!(app.last_total_tokens(), Some(11));
    }

    #[test]
    fn session_path_change_is_local_only() {
        let mut app = App::new();
        app.set_context_window(4096);
        app.record_usage(Some(Usage {
            prompt_tokens: 10,
            completion_tokens: 1,
            total_tokens: 11,
            prompt_tokens_details: None,
        }));
        let anchor = app.prompt_anchor();
        let epoch = app.backend_epoch();
        app.open_config();
        let session_row = Field::ORDER
            .iter()
            .position(|field| *field == Field::SessionFile)
            .expect("session row");
        for _ in 0..session_row {
            app.config_move(Direction::Down);
        }
        for c in "s.json".chars() {
            app.config_insert(c);
        }
        let change = app.close_config(true).expect("the path is valid");
        assert_eq!(change.action, Applied::RenderOnly);
        app.commit_config(change);
        assert_eq!(app.config().session_file, "s.json");
        assert_eq!(
            app.backend_epoch(),
            epoch,
            "no backend rebuild or epoch bump"
        );
        assert_eq!(app.prompt_anchor(), anchor);
        assert_eq!(app.context_window(), Some(4096));
        assert_eq!(app.last_total_tokens(), Some(11));
    }

    #[test]
    fn token_limit_change_keeps_measurements_and_opens_recaps_again() {
        let mut app = App::new();
        app.set_context_window(4096);
        app.record_usage(Some(Usage {
            prompt_tokens: 10,
            completion_tokens: 1,
            total_tokens: 11,
            prompt_tokens_details: None,
        }));
        for _ in 0..RECAP_FAILURE_LIMIT {
            app.recap_failed();
        }
        assert!(app.recap_blocked());
        let anchor = app.prompt_anchor();
        app.open_config();
        let limit_row = Field::ORDER
            .iter()
            .position(|field| *field == Field::ContextLimit)
            .expect("context limit row");
        for _ in 0..limit_row {
            app.config_move(Direction::Down);
        }
        app.config_backspace();
        for c in "100".chars() {
            app.config_insert(c);
        }
        let change = app.close_config(true).expect("the limit is valid");
        assert_eq!(change.action, Applied::Reconfigured);
        app.commit_config(change);
        assert_eq!(app.config().context_budget(), Some(100));
        assert!(
            !app.recap_blocked(),
            "raising the limit is the notice's remedy"
        );
        assert_eq!(app.prompt_anchor(), anchor);
        assert_eq!(app.context_window(), Some(4096));
        assert_eq!(app.last_total_tokens(), Some(11));
    }

    #[test]
    fn character_change_is_prepared_before_state_moves_and_resets_recaps() {
        let mut app = App::new();
        app.push_message(Role::User, "keep until commit");
        for _ in 0..RECAP_FAILURE_LIMIT {
            app.recap_failed();
        }
        assert!(app.recap_blocked());
        app.open_characters(vec![card("Solo", &[])]);
        app.character_move(Direction::Down);
        let prepared = app.prepare_character();
        let persona = match prepared {
            CharacterChange::Fresh(Some(persona)) => *persona,
            other => panic!("expected a fresh persona, got {other:?}"),
        };
        assert!(
            app.persona.is_none(),
            "preparing does not install the persona"
        );
        assert_eq!(app.messages[0].content, "keep until commit");
        assert!(app.recap_blocked(), "preparing does not reset recaps");

        app.commit_character(Some(persona));
        assert!(app.persona.is_some());
        assert!(
            app.messages
                .iter()
                .all(|message| message.content != "keep until commit")
        );
        assert!(!app.recap_blocked());
        assert!(app.char_screen().is_none());
    }

    #[test]
    fn submit_ignores_blank_input() {
        let mut app = App::new();
        app.input.push_str("  \t ");

        assert_eq!(app.submit(), Submit::Empty);
        assert!(app.messages.is_empty());
        assert_eq!(app.partials().len(), 0);
        assert_eq!(app.input, "");
    }

    #[test]
    fn submit_recognizes_quit_through_surrounding_blanks() {
        let mut app = App::new();
        app.input.push_str("  quit  ");

        assert_eq!(app.submit(), Submit::Quit);
        assert!(app.quit);
        assert!(app.messages.is_empty());
        assert_eq!(app.partials().len(), 0);
    }

    #[test]
    fn estimate_stream_tokens_has_no_per_entry_allowance() {
        assert_eq!(estimate_stream_tokens(""), 0);
        assert_eq!(estimate_stream_tokens("abc"), 0);
        assert_eq!(estimate_stream_tokens("abcd"), 1);
        assert_eq!(estimate_stream_tokens("abcde"), 1);
        // Non-ASCII characters count whole, not four to a token.
        assert_eq!(estimate_stream_tokens("漢字漢字"), 4);
        assert_eq!(estimate_stream_tokens("héllo"), 2);
    }

    #[test]
    fn live_tps_divides_tokens_by_the_measured_span() {
        let mut app = App::new();
        app.begin(RequestId(0), "prompt".to_string());
        let before = Instant::now();
        app.append_delta(RequestId(0), "abcdefgh"); // 8 chars -> 2 tokens
        let probe = before + Duration::from_secs(1);
        let (_, span) = app.live_throughput(probe).expect("a started reply");
        let started = probe - span;

        assert_eq!(app.live_tps(started + Duration::from_secs(2)), Some(1.0));
        assert_eq!(app.live_tps(started + Duration::from_millis(100)), None);
    }

    #[test]
    fn compact_with_a_replaced_count_beyond_the_history_replaces_everything() {
        let mut app = App::new();
        app.push_message(Role::User, "hi");
        app.push_message(Role::Agent, "hello");

        assert_eq!(app.compact("recap".to_string(), 9), 2);
        let contents: Vec<&str> = app.messages.iter().map(|m| m.content.as_str()).collect();
        assert_eq!(contents, vec!["recap"]);
    }

    #[test]
    fn compact_keeps_a_status_notice_after_the_last_entry() {
        let mut app = App::new();
        app.push_message(Role::User, "hi");
        app.push_message(Role::Agent, "hello");
        app.push_message(Role::System, "late notice");

        assert_eq!(app.compact("recap".to_string(), 9), 2);
        let kept: Vec<(&Role, &str)> = app
            .messages
            .iter()
            .map(|message| (&message.role, message.content.as_str()))
            .collect();
        assert_eq!(
            kept,
            vec![(&Role::Summary, "recap"), (&Role::System, "late notice")]
        );
    }

    #[test]
    fn should_compact_leaves_a_lone_oversized_turn_alone() {
        let huge = "x".repeat(100_000);
        let history = turns(&[&huge]);

        assert!(estimate_tokens(&history) > 1000);
        assert!(
            !should_compact(&history, 1000, None),
            "the only turn can never be dropped, so there is nothing to recap"
        );
    }

    #[test]
    fn lone_oversized_turn_has_a_bounded_request_fallback() {
        let huge = format!("opening {} closing", "x".repeat(4000));
        let history = turns(&[&huge]);
        let before = history.clone();

        let trim = trim_oversized_request(&history, 200).expect("a bounded request copy");
        assert!(estimate_tokens(&trim.history) <= 200);
        assert!(trim.omitted > 0);
        assert!(trim.history[0].content.contains("tokens omitted"));
        assert_eq!(history, before, "the stored turn is not rewritten");

        // If even the marker cannot fit, the caller must use its visible error path
        // rather than sending an over-budget request or rewriting the turn.
        assert!(trim_oversized_request(&history, 1).is_none());
    }

    /// A card as the picker sees it: the name and scenarios are what the screen reads.
    fn card(name: &str, scenarios: &[&str]) -> Character {
        Character {
            name: name.to_string(),
            path: PathBuf::from(format!("{name}.json")),
            scenarios: scenarios
                .iter()
                .map(|scenario| (*scenario).to_string())
                .collect(),
            description: String::new(),
            personality: String::new(),
            system_notes: String::new(),
            post_history: String::new(),
            first_mes: String::new(),
            greetings: Vec::new(),
            art: None,
        }
    }

    /// The same card with the openings a V2 card carries: `first_mes` is what it opens
    /// with and `greetings` the alternates offered beside it, which is all the picker's
    /// third step reads.
    fn card_openings(
        name: &str,
        scenarios: &[&str],
        first_mes: &str,
        greetings: &[&str],
    ) -> Character {
        Character {
            first_mes: first_mes.to_string(),
            greetings: greetings
                .iter()
                .map(|greeting| (*greeting).to_string())
                .collect(),
            ..card(name, scenarios)
        }
    }

    /// A one-pixel PNG standing in for the art a card carries. This module reads no
    /// files, so the bytes have to arrive already in hand — which is exactly how the
    /// picker hands them over.
    fn one_pixel_png() -> Vec<u8> {
        let mut out = Vec::new();
        let mut encoder = png::Encoder::new(&mut out, 1, 1);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().expect("a header is written");
        writer
            .write_image_data(&[255, 255, 255, 255])
            .expect("the pixel is written");
        writer.finish().expect("the file is closed");
        out
    }

    /// Three cards in the order a scan lists them: one scenario, two scenarios, none.
    fn cards() -> Vec<Character> {
        vec![
            card("Lone", &["Only its story."]),
            card("Aurelia", &["First story.", "Second story."]),
            card("Solo", &[]),
        ]
    }

    /// Walk the caret down `steps` rows on the open F3 screen.
    fn walk(app: &mut App, steps: usize) {
        for _ in 0..steps {
            app.character_move(Direction::Down);
        }
    }

    #[test]
    fn the_picker_follows_the_confirmed_directory_and_not_the_row() {
        let mut app = App::new();
        assert!(!app.characters_enabled(), "nothing confirmed: F3 stays off");

        app.set_config(Config {
            characters_dir: "no/such/directory".to_string(),
            ..Config::default()
        });
        assert!(
            !app.characters_enabled(),
            "a configured row is not a confirmed directory, and this module never stats one"
        );

        app.set_characters_dir(Some(PathBuf::from("cards/aria")));
        assert_eq!(app.characters_dir(), Some(Path::new("cards/aria")));
        assert!(app.characters_enabled());

        app.set_characters_dir(None);
        assert!(
            app.characters_dir().is_none() && !app.characters_enabled(),
            "a path that is not a directory takes the picker back away"
        );
    }

    #[test]
    fn character_screen_opens_on_the_character_in_play() {
        let mut app = App::new();
        app.open_characters(cards());
        assert_eq!(
            app.char_screen().expect("the screen is open").selected(),
            0,
            "with no character in play the caret starts on (none)"
        );

        app.character_move(Direction::Down);
        assert!(
            !app.pick_character(),
            "Lone offers a scenario, so the picker asks first"
        );
        assert!(app.pick_character(), "(none) commits Lone");
        assert_eq!(app.character_name(), Some("Lone"));

        app.open_characters(cards());
        let screen = app.char_screen().expect("the screen is open");
        assert_eq!(screen.step(), CharStep::Characters);
        assert_eq!(screen.selected(), 1, "row 0 is (none), so Lone is row 1");
    }

    #[test]
    fn duplicate_card_names_keep_distinct_active_identities() {
        let mut first = card("Same", &[]);
        first.path = PathBuf::from("a/Same.json");
        let mut second = card("Same", &[]);
        second.path = PathBuf::from("b/Same.json");
        let cards = vec![first, second];
        let mut app = App::new();

        app.open_characters(cards.clone());
        app.character_move(Direction::Down);
        assert!(app.pick_character());
        assert_eq!(
            app.persona_card().expect("the first card is in play").path,
            cards[0].path
        );

        app.open_characters(cards.clone());
        assert_eq!(app.char_screen().expect("open").selected(), 1);
        app.character_move(Direction::Down);
        assert!(app.pick_character());
        assert_eq!(
            app.persona_card().expect("the second card is in play").path,
            cards[1].path
        );

        app.open_characters(cards);
        assert_eq!(
            app.char_screen().expect("open").selected(),
            2,
            "the same display name must not select the first card again"
        );
        assert_eq!(app.character_name(), Some("Same"));
    }

    #[test]
    fn character_screen_caret_stops_at_the_first_and_last_row() {
        let mut app = App::new();
        app.open_characters(cards());

        app.character_move(Direction::Up);
        assert_eq!(app.char_screen().expect("open").selected(), 0);
        walk(&mut app, cards().len() + 2);
        assert_eq!(
            app.char_screen().expect("open").selected(),
            cards().len(),
            "the last card's row is the last row"
        );
    }

    #[test]
    fn character_screen_none_row_clears_the_persona() {
        let mut app = App::new();
        app.open_characters(cards());
        app.character_move(Direction::Down);
        assert!(!app.pick_character(), "Lone steps to its scenarios");
        assert!(app.pick_character(), "and (none) commits it");

        app.open_characters(cards());
        app.character_move(Direction::Up);
        assert!(app.pick_character());

        assert!(app.char_screen().is_none());
        assert_eq!(app.persona(), None);
        assert_eq!(app.character_name(), None);
        let notice = app.messages.last().expect("a notice");
        assert_eq!(notice.role, Role::System);
        assert_eq!(notice.content, "character: none");
    }

    #[test]
    fn the_persona_post_history_expands_the_card_macros() {
        let mut app = App::new();
        app.set_config(Config {
            user_name: "Efren".to_string(),
            ..Config::default()
        });
        let mut written = card("Aria", &[]);
        written.post_history = "{{char}} answers {{user}} briefly.".to_string();

        app.open_characters(vec![written]);
        app.character_move(Direction::Down);
        assert!(app.pick_character());

        assert_eq!(
            app.persona_post_history().as_deref(),
            Some("Aria answers Efren briefly."),
            "the post-history expands {{char}}/{{user}} like every other card text"
        );
        assert!(
            !app.persona().expect("a persona").contains("briefly"),
            "the prompt does not absorb the post-history; the request folds the two"
        );
    }

    #[test]
    fn an_unwritten_or_blank_post_history_is_none() {
        for blank in ["", "   \n\t "] {
            let mut app = App::new();
            let mut unwritten = card("Aria", &[]);
            unwritten.post_history = blank.to_string();
            app.open_characters(vec![unwritten]);
            app.character_move(Direction::Down);
            assert!(app.pick_character());

            assert_eq!(
                app.persona_post_history(),
                None,
                "a card writing {blank:?} must send no post-history line"
            );
            assert_eq!(
                app.character_name(),
                Some("Aria"),
                "the persona is still in play; only its post-history is absent"
            );
        }

        assert_eq!(
            App::new().persona_post_history(),
            None,
            "no character in play means no post-history to send"
        );
    }

    #[test]
    fn choosing_none_clears_the_post_history_with_the_persona() {
        let mut app = App::new();
        let mut written = card("Aria", &[]);
        written.post_history = "Keep it short.".to_string();

        app.open_characters(vec![written.clone()]);
        app.character_move(Direction::Down);
        assert!(app.pick_character());
        assert_eq!(
            app.persona_post_history().as_deref(),
            Some("Keep it short.")
        );

        app.open_characters(vec![written]);
        app.character_move(Direction::Up);
        assert!(app.pick_character(), "(none) clears the character");

        assert_eq!(app.persona(), None);
        assert_eq!(
            app.persona_post_history(),
            None,
            "the post-history is cleared in step with the prompt it rides beside"
        );
    }

    #[test]
    fn the_me_card_names_the_user() {
        let mut app = App::new();
        app.set_config(Config {
            user_name: "Efren".to_string(),
            ..Config::default()
        });
        assert_eq!(
            app.user_name(),
            "Efren",
            "with no Me card the settings name"
        );
        assert_eq!(app.actor_label(Role::User), "Efren");

        app.set_self_card(Some(card("Efren Yevale", &[])));
        assert_eq!(
            app.user_name(),
            "Efren Yevale",
            "the Me card outranks the configured name"
        );
        assert_eq!(
            app.actor_label(Role::User),
            "Efren Yevale",
            "and the label on a turn reads the same accessor"
        );

        app.set_self_card(Some(card("   ", &[])));
        assert_eq!(
            app.user_name(),
            "Efren",
            "a Me card naming nothing falls back rather than labelling a turn blank"
        );
    }

    #[test]
    fn the_self_profile_expands_its_macros() {
        let mut app = App::new();
        app.set_config(Config {
            user_name: "Efren".to_string(),
            ..Config::default()
        });
        let mut aria = card("Aria", &[]);
        aria.description = "A dryad of the Eldoria glade.".to_string();
        app.open_characters(vec![aria]);
        app.character_move(Direction::Down);
        assert!(app.pick_character());

        let mut me = card("Efren", &[]);
        me.description =
            "Writes Rust; {{char}} should keep replies short for {{user}}.".to_string();
        app.set_self_card(Some(me));

        assert_eq!(
            app.self_profile().as_deref(),
            Some("Writes Rust; Aria should keep replies short for Efren."),
            "{{char}} resolves to the card in play, which is why this is not scanned that way"
        );
        assert!(
            !app.persona().expect("a persona").contains("Writes Rust"),
            "the profile rides beside the prompt, never inside it"
        );
    }

    #[test]
    fn no_me_card_or_a_blank_one_sends_no_profile() {
        assert_eq!(App::new().self_profile(), None, "no Me card, no profile");

        let mut app = App::new();
        let mut blank = card("Efren", &[]);
        blank.description = "  \n\t ".to_string();
        app.set_self_card(Some(blank));
        assert_eq!(
            app.self_profile(),
            None,
            "a Me card describing nothing adds no line to the request"
        );
    }

    #[test]
    fn character_screen_commits_a_card_with_no_scenario_at_once() {
        let mut app = App::new();
        app.open_characters(cards());
        walk(&mut app, 3);
        assert!(
            app.pick_character(),
            "a card offering no scenario at all has nothing to ask",
        );
        assert_eq!(app.character_name(), Some("Solo"));
        assert_eq!(app.persona().expect("a persona"), "You are Solo.");
    }

    #[test]
    fn a_one_scenario_card_asks_and_its_none_row_plays_no_scenario() {
        let mut app = App::new();
        app.open_characters(cards());
        app.character_move(Direction::Down);

        assert!(
            !app.pick_character(),
            "a card offering one scenario is asked which scenario to play",
        );
        let screen = app.char_screen().expect("the screen is still open");
        assert_eq!(screen.step(), CharStep::Scenario);
        assert_eq!(screen.selected(), 0, "the caret starts on (none)");
        assert_eq!(
            screen.row_count(),
            2,
            "(none) above the card's one scenario is what makes it a choice",
        );
        assert_eq!(screen.scenarios(), ["Only its story."]);

        assert!(
            app.pick_character(),
            "(none) is reachable on a one-scenario card and commits",
        );
        assert!(app.char_screen().is_none(), "and the screen closes on it");
        assert_eq!(app.character_name(), Some("Lone"));
        assert_eq!(
            app.persona_scenario(),
            None,
            "row 0 commits the persona with no scenario in play",
        );
        let played = app.persona().expect("a persona").to_string();
        assert!(
            !played.contains("Scenario:"),
            "and leaves no scenario clause in the prompt: {played}",
        );
        assert_eq!(
            app.messages.last().expect("a notice").content,
            "character: Lone",
            "the notice says no scenario is in play",
        );
    }

    #[test]
    fn a_one_scenario_cards_own_scenario_is_the_row_under_none() {
        let mut app = App::new();
        app.open_characters(cards());
        app.character_move(Direction::Down);
        assert!(!app.pick_character(), "Lone steps to her scenarios");
        app.character_move(Direction::Down);

        assert!(app.pick_character(), "row 1 is the card's only scenario");
        assert_eq!(
            app.persona_scenario(),
            Some("Only its story."),
            "the scenario its row named is the one in play",
        );
        let played = app.persona().expect("a persona").to_string();
        assert!(
            played.contains("Scenario: Only its story."),
            "a card's one scenario is only ever dropped by its row: {played}",
        );
        assert_eq!(
            app.messages.last().expect("a notice").content,
            "character: Lone · scenario: Only its story.",
            "and the notice names the scenario the row chose",
        );
    }

    #[test]
    fn character_screen_two_scenarios_step_to_the_scenario_list() {
        let mut app = App::new();
        app.open_characters(cards());
        walk(&mut app, 2);

        assert!(
            !app.pick_character(),
            "choosing a card with two scenarios commits nothing yet"
        );
        let screen = app.char_screen().expect("the screen is still open");
        assert_eq!(screen.step(), CharStep::Scenario);
        assert_eq!(screen.selected(), 0, "the caret starts on (none)");
        assert_eq!(screen.scenarios(), ["First story.", "Second story."]);

        assert!(
            app.pick_character(),
            "(none) is a row of its own and commits",
        );
        let base = app.persona().expect("a persona").to_string();
        assert!(
            !base.contains("Scenario:"),
            "(none) leaves no scenario clause in the prompt: {base}",
        );
        assert_eq!(
            app.messages.last().expect("a notice").content,
            "character: Aurelia",
            "and the notice says no scenario is in play",
        );
    }

    #[test]
    fn character_screen_named_scenario_composes_a_different_persona() {
        let mut app = App::new();
        app.open_characters(cards());
        walk(&mut app, 2);
        assert!(!app.pick_character());
        assert!(app.pick_character(), "(none)");
        let base = app.persona().expect("a persona").to_string();

        app.open_characters(cards());
        assert_eq!(
            app.char_screen().expect("open").selected(),
            2,
            "the caret reopens on Aurelia, who is in play"
        );
        assert!(!app.pick_character());
        app.character_move(Direction::Down);
        assert!(app.pick_character());

        let chosen = app.persona().expect("a persona").to_string();
        assert!(chosen.contains("Scenario: First story."), "{chosen}");
        assert!(
            chosen.starts_with(&base),
            "a scenario is the base persona with its line appended"
        );
    }

    #[test]
    fn character_screen_notice_names_the_scenario_but_never_the_prompt() {
        let mut app = App::new();
        app.open_characters(cards());
        walk(&mut app, 2);
        assert!(!app.pick_character());
        app.character_move(Direction::Down);
        assert!(app.pick_character());

        let notice = app.messages.last().expect("a notice");
        assert_eq!(
            notice.content,
            "character: Aurelia · scenario: First story."
        );
        let history: String = app
            .messages
            .iter()
            .map(|message| message.content.as_str())
            .collect();
        assert!(
            !history.contains("You are Aurelia"),
            "the composed prompt stays out of the history"
        );
    }

    #[test]
    fn character_screen_back_returns_from_the_scenario_list_to_the_card() {
        let mut app = App::new();
        app.open_characters(cards());
        walk(&mut app, 2);
        assert!(!app.pick_character());

        app.character_back();
        let screen = app.char_screen().expect("the screen is still open");
        assert_eq!(screen.step(), CharStep::Characters);
        assert_eq!(
            screen.selected(),
            2,
            "the caret stays on the card it came from"
        );

        app.character_back();
        assert_eq!(
            app.char_screen().expect("open").step(),
            CharStep::Characters,
            "the card list has nowhere further back to go"
        );
    }

    #[test]
    fn a_one_scenario_card_with_alternate_openings_walks_the_scenario_list_first() {
        let mut app = App::new();
        app.open_characters(vec![card_openings(
            "Aria",
            &["Only its story."],
            "The kitchen is open.",
            &["First the broth.", "Then the fire."],
        )]);
        app.character_move(Direction::Down);

        assert!(
            !app.pick_character(),
            "the scenario list comes first, and its one scenario is a row of that list",
        );
        let screen = app.char_screen().expect("the screen is still open");
        assert_eq!(screen.step(), CharStep::Scenario);
        assert_eq!(screen.selected(), 0, "the caret starts on (none)");

        assert!(
            !app.pick_character(),
            "(none) settles the scenario, and the openings still need a choice",
        );
        let screen = app.char_screen().expect("the screen is still open");
        assert_eq!(screen.step(), CharStep::Greeting);
        assert_eq!(
            screen.selected(),
            0,
            "the caret starts on the card's own opening, not on a label",
        );
        assert_eq!(
            screen.row_count(),
            3,
            "the card's own opening plus its two alternates"
        );
        assert_eq!(
            screen.openings(),
            ["The kitchen is open.", "First the broth.", "Then the fire."],
            "the card's own opening leads its alternates, in the order the card wrote them",
        );
    }

    #[test]
    fn a_one_scenario_card_walked_through_both_lists_plays_the_scenario_it_chose() {
        let mut app = App::new();
        app.open_characters(vec![card_openings(
            "Aria",
            &["Only its story."],
            "The kitchen is open.",
            &["First the broth."],
        )]);
        app.character_move(Direction::Down);
        assert!(
            !app.pick_character(),
            "one scenario is a choice now, so the scenario list comes first",
        );
        app.character_move(Direction::Down);
        assert!(
            !app.pick_character(),
            "row 1 is that scenario, and the two openings still ask which one",
        );
        assert_eq!(
            app.char_screen().expect("open").step(),
            CharStep::Greeting,
            "the scenario step walked on to the openings",
        );

        assert!(app.pick_character(), "the opening step commits");
        assert_eq!(
            app.persona_scenario(),
            Some("Only its story."),
            "the scenario chosen before the openings survives to the commit",
        );
        assert!(
            app.persona()
                .expect("a prompt")
                .contains("Scenario: Only its story."),
            "and reaches the prompt the walk ends with",
        );
    }

    #[test]
    fn the_opening_step_has_one_row_per_opening_and_its_own_first_leads() {
        let mut app = App::new();
        app.open_characters(vec![card_openings(
            "Chef",
            &[],
            "Hands up the apron.",
            &["The ticket printer starts.", "The walk-in door opens."],
        )]);
        app.character_move(Direction::Down);
        assert!(!app.pick_character(), "three openings ask which one");

        let screen = app.char_screen().expect("the screen is still open");
        assert_eq!(
            screen.row_count(),
            screen.openings().len(),
            "no way-out row: the rows are the openings themselves",
        );
        assert_eq!(screen.row_count(), 3);
        assert_eq!(
            screen.openings()[0],
            "Hands up the apron.",
            "the card's own opening is the first row the caret starts on",
        );
    }

    #[test]
    fn the_first_opening_row_commits_the_cards_own_first_message() {
        let mut app = App::new();
        app.open_characters(vec![card_openings(
            "Aria",
            &[],
            "The kitchen is open.",
            &["First the broth."],
        )]);
        app.character_move(Direction::Down);
        assert!(!app.pick_character(), "the openings need a choice");
        assert!(
            app.pick_character(),
            "row 0 is the card's own opening, named by its own text",
        );

        let persona = app.persona.as_ref().expect("a persona");
        assert_eq!(persona.opening.as_deref(), Some("The kitchen is open."));
    }

    #[test]
    fn a_card_with_its_own_opening_and_one_alternate_asks_and_commits_either() {
        for (row, expected) in [(0, "The kitchen is open."), (1, "First the broth.")] {
            let mut app = App::new();
            app.open_characters(vec![card_openings(
                "Aria",
                &[],
                "The kitchen is open.",
                &["First the broth."],
            )]);
            app.character_move(Direction::Down);
            assert!(
                !app.pick_character(),
                "its own opening and one alternate are two openings to choose between",
            );
            walk(&mut app, row);
            assert!(app.pick_character());
            assert_eq!(
                app.persona.as_ref().expect("a persona").opening.as_deref(),
                Some(expected),
                "row {row} commits the opening whose text it shows",
            );
        }
    }

    #[test]
    fn an_opening_row_commits_that_alternate_and_not_the_cards_own_opening() {
        let mut app = App::new();
        app.open_characters(vec![card_openings(
            "Aria",
            &[],
            "The kitchen is open.",
            &["First the broth.", "Then the fire."],
        )]);
        app.character_move(Direction::Down);
        assert!(!app.pick_character());
        walk(&mut app, 2);
        assert!(app.pick_character());

        let persona = app.persona.as_ref().expect("a persona");
        assert_eq!(persona.opening.as_deref(), Some("Then the fire."));
    }

    #[test]
    fn a_two_scenario_two_opening_card_walks_all_three_lists() {
        let mut app = App::new();
        app.open_characters(vec![card_openings(
            "Chef",
            &["The service starts.", "The market at dawn."],
            "Hands up the apron.",
            &["The ticket printer starts.", "The walk-in door opens."],
        )]);
        app.character_move(Direction::Down);
        assert!(!app.pick_character(), "two scenarios ask which one to play");
        assert_eq!(app.char_screen().expect("open").step(), CharStep::Scenario,);

        app.character_move(Direction::Down);
        assert!(
            !app.pick_character(),
            "the openings still wait for their own row",
        );
        let screen = app.char_screen().expect("the screen is still open");
        assert_eq!(screen.step(), CharStep::Greeting);
        assert_eq!(
            screen.selected(),
            0,
            "the opening caret starts on the card's own opening",
        );

        app.character_move(Direction::Down);
        assert!(app.pick_character(), "the opening step commits");
        let persona = app.persona.as_ref().expect("a persona");
        assert_eq!(
            persona.opening.as_deref(),
            Some("The ticket printer starts."),
        );
        assert_eq!(
            persona.scenario.as_deref(),
            Some("The service starts."),
            "the scenario chosen two steps back survives to the commit",
        );
    }

    #[test]
    fn back_from_the_openings_lands_on_the_scenario_row_it_came_from() {
        let mut app = App::new();
        app.open_characters(vec![card_openings(
            "Chef",
            &["The service starts.", "The market at dawn."],
            "Hands up the apron.",
            &["The ticket printer starts."],
        )]);
        app.character_move(Direction::Down);
        assert!(!app.pick_character());
        app.character_move(Direction::Down);
        assert!(!app.pick_character(), "the scenario row it left is row 1");
        assert_eq!(app.char_screen().expect("open").step(), CharStep::Greeting,);

        app.character_back();
        let screen = app.char_screen().expect("the screen is still open");
        assert_eq!(screen.step(), CharStep::Scenario);
        assert_eq!(
            screen.selected(),
            1,
            "the caret returns to the scenario row it came from",
        );

        app.character_back();
        let screen = app.char_screen().expect("the screen is still open");
        assert_eq!(screen.step(), CharStep::Characters);
        assert_eq!(screen.selected(), 1, "and then to the card");
    }

    #[test]
    fn back_from_the_openings_of_a_card_that_showed_no_scenarios_goes_to_the_cards() {
        let mut app = App::new();
        app.open_characters(vec![card_openings(
            "Aria",
            &[],
            "The kitchen is open.",
            &["First the broth."],
        )]);
        app.character_move(Direction::Down);
        assert!(
            !app.pick_character(),
            "straight to the openings, no scenarios shown"
        );

        app.character_back();
        let screen = app.char_screen().expect("the screen is still open");
        assert_eq!(
            screen.step(),
            CharStep::Characters,
            "there is no scenario list to go back to",
        );
        assert_eq!(
            screen.selected(),
            1,
            "the caret lands on the card it came from"
        );
    }

    #[test]
    fn a_two_scenario_card_with_no_alternate_openings_commits_from_the_scenario_step() {
        let mut app = App::new();
        app.open_characters(cards());
        walk(&mut app, 2);
        assert!(!app.pick_character(), "Aurelia steps to her scenarios");

        assert!(
            app.pick_character(),
            "with no openings the scenario step is the last step",
        );
        assert!(app.char_screen().is_none(), "and the screen closes on it");
        assert!(
            app.persona.as_ref().expect("a persona").opening.is_none(),
            "a card that writes no opening seeds nothing",
        );
    }

    #[test]
    fn a_card_writing_no_first_mes_lists_only_its_alternates() {
        let mut app = App::new();
        app.open_characters(vec![card_openings(
            "Aria",
            &[],
            "",
            &["First the broth.", "Then the fire."],
        )]);
        app.character_move(Direction::Down);
        assert!(!app.pick_character(), "the alternates still need a choice");

        let screen = app.char_screen().expect("the screen is still open");
        assert_eq!(
            screen.openings(),
            ["First the broth.", "Then the fire."],
            "a card that wrote no opening of its own leads with no placeholder",
        );
        assert!(app.pick_character(), "row 0 is the first alternate");
        assert_eq!(
            app.persona.as_ref().expect("a persona").opening.as_deref(),
            Some("First the broth."),
            "and it seeds the opening its row named",
        );
    }

    #[test]
    fn a_card_with_a_blank_first_mes_and_one_alternate_does_not_ask() {
        let mut app = App::new();
        app.open_characters(vec![card_openings(
            "Aria",
            &[],
            "   ",
            &["First the broth."],
        )]);
        app.character_move(Direction::Down);
        assert!(
            app.pick_character(),
            "one alternate is the card's only opening, so there is nothing to choose",
        );
        assert_eq!(
            app.persona.as_ref().expect("a persona").opening.as_deref(),
            Some("First the broth."),
            "and that one opening seeds the fresh conversation",
        );
    }

    #[test]
    fn the_chosen_opening_opens_the_fresh_conversation_as_the_characters_turn() {
        let mut app = App::new();
        app.push_message(Role::User, "before the choice");
        app.push_message(Role::Agent, "answering as itself");

        app.open_characters(vec![card_openings(
            "Aria",
            &["Only its story."],
            "The kitchen is open.",
            &["First the broth.", "Then the fire."],
        )]);
        app.character_move(Direction::Down);
        assert!(!app.pick_character(), "the scenario list comes first");
        app.character_move(Direction::Down);
        assert!(
            !app.pick_character(),
            "row 1 is its scenario, and the openings still wait",
        );
        app.character_move(Direction::Down);
        assert!(
            app.pick_character(),
            "row 1 of the openings is an alternate"
        );

        let turns: Vec<(Role, &str)> = app
            .messages
            .iter()
            .map(|message| (message.role, message.content.as_str()))
            .collect();
        assert_eq!(
            turns,
            [
                (Role::System, "character: Aria · scenario: Only its story."),
                (Role::Agent, "First the broth."),
            ],
            "the notice, then the opening: what the previous persona said is gone",
        );
        assert_eq!(
            app.actor_label(Role::Agent),
            "Aria",
            "the opening is authored by the character, so it renders under its name",
        );
        assert!(
            !app.persona()
                .expect("a prompt")
                .contains("First the broth."),
            "the opening is a turn of the history, never part of the system prompt",
        );
    }

    #[test]
    fn character_screen_closing_without_a_commit_leaves_the_persona_alone() {
        let mut app = App::new();
        app.open_characters(cards());
        app.character_move(Direction::Down);
        assert!(!app.pick_character(), "Lone steps to her scenarios");
        app.character_move(Direction::Down);
        assert!(app.pick_character(), "row 1 commits Lone with its story");
        let before = app.persona().expect("a persona").to_string();

        app.open_characters(cards());
        assert_eq!(app.char_screen().expect("open").selected(), 1);
        app.character_move(Direction::Down);
        assert!(!app.pick_character(), "Aurelia steps to the scenario list");
        app.close_characters();

        assert!(app.char_screen().is_none());
        assert_eq!(app.persona().expect("a persona"), before);
        assert_eq!(app.messages.len(), 1, "closing says nothing");
    }

    #[test]
    fn the_persona_prompt_and_opening_expand_the_card_macros() {
        let mut app = App::new();
        app.set_config(Config {
            user_name: "Efren".to_string(),
            ..Config::default()
        });
        let mut card = card_openings(
            "Aria",
            &["{{char}} meets {{user}}."],
            "{{char}}: welcome, {{user}}.",
            &[],
        );
        card.description = "{{char}} is a guide for {{user}}.".to_string();

        app.open_characters(vec![card]);
        app.character_move(Direction::Down);
        assert!(!app.pick_character(), "the scenario list comes first");
        app.character_move(Direction::Down);
        assert!(app.pick_character(), "one scenario and one opening commit");

        let prompt = app.persona().expect("a persona");
        assert!(prompt.contains("Aria is a guide for Efren."), "{prompt}");
        assert!(prompt.contains("Scenario: Aria meets Efren."), "{prompt}");

        let notice = app.messages.first().expect("the choice notice");
        assert_eq!(
            notice.content, "character: Aria · scenario: Aria meets Efren.",
            "the notice names the scenario with the names it plays under"
        );
        assert_eq!(
            app.messages.last().expect("the opening").content,
            "Aria: welcome, Efren.",
            "the opening seeds the history with its macros expanded"
        );

        app.set_config(Config {
            user_name: "Sam".to_string(),
            ..Config::default()
        });
        assert!(
            app.persona()
                .expect("a persona")
                .contains("Aria is a guide for Sam."),
            "the prompt follows the user name in force when the backend is rebuilt"
        );
    }

    #[test]
    fn character_screen_recommitting_the_card_in_play_changes_nothing() {
        let mut app = App::new();
        app.open_characters(cards());
        app.character_move(Direction::Down);
        assert!(!app.pick_character(), "Lone steps to her scenarios");
        app.character_move(Direction::Down);
        assert!(app.pick_character(), "row 1 commits Lone with its story");
        app.push_message(Role::User, "keep me");

        app.open_characters(cards());
        assert!(!app.pick_character(), "the caret is already on Lone");
        app.character_move(Direction::Down);
        assert!(
            !app.pick_character(),
            "and the scenario row it returns to is the one already in play",
        );
        assert!(app.char_screen().is_none(), "Enter still closes the screen");
        let contents: Vec<&str> = app
            .messages
            .iter()
            .map(|message| message.content.as_str())
            .collect();
        assert_eq!(
            contents,
            ["character: Lone · scenario: Only its story.", "keep me"],
            "no second notice, and the conversation stays"
        );
    }

    #[test]
    fn a_new_character_opens_a_fresh_conversation() {
        let mut app = App::new();
        app.open_characters(cards());
        app.character_move(Direction::Down);
        assert!(!app.pick_character(), "Lone steps to her scenarios");
        app.character_move(Direction::Down);
        assert!(app.pick_character()); // Lone, on its (none) row
        app.push_message(Role::User, "hello Lone");
        app.push_message(Role::Agent, "as you wish");

        app.open_characters(cards());
        walk(&mut app, 2); // the caret opens on Lone's row; two down is Solo
        assert!(app.pick_character());

        let contents: Vec<&str> = app
            .messages
            .iter()
            .map(|message| message.content.as_str())
            .collect();
        assert_eq!(
            contents,
            ["character: Solo"],
            "what the old character said is gone, only the notice remains"
        );
        assert_eq!(app.character_name(), Some("Solo"));
        assert!(!app.budget_tokens().1, "the old turns' measurement goes");
    }

    #[test]
    fn a_character_switch_forgets_the_wiped_conversations_measurements() {
        let mut app = App::new();
        app.settle_reply(40, Duration::from_secs(2));
        app.record_usage(Some(Usage {
            prompt_tokens: 400,
            completion_tokens: 20,
            total_tokens: 420,
            prompt_tokens_details: Some(PromptCache { cached_tokens: 100 }),
        }));
        assert!(app.session_tps().is_some() && app.last_total_tokens().is_some());

        app.open_characters(cards());
        app.character_move(Direction::Down);
        assert!(!app.pick_character(), "Lone steps to her scenarios");
        assert!(app.pick_character(), "(none) commits Lone");

        assert_eq!(
            app.session_tps(),
            None,
            "the average described the turns the choice wiped"
        );
        assert_eq!(app.last_tps(), None);
        assert_eq!(app.last_total_tokens(), None);
        assert_eq!(app.prompt_cache(), None);
    }

    #[test]
    fn choosing_none_clears_the_conversation_too() {
        let mut app = App::new();
        app.open_characters(cards());
        app.character_move(Direction::Down);
        assert!(!app.pick_character(), "Lone steps to her scenarios");
        app.character_move(Direction::Down);
        assert!(app.pick_character()); // Lone, on its (none) row
        app.push_message(Role::User, "hello Lone");

        app.open_characters(cards());
        app.character_move(Direction::Up); // the caret opens on Lone; up is (none)
        assert!(app.pick_character());

        let contents: Vec<&str> = app
            .messages
            .iter()
            .map(|message| message.content.as_str())
            .collect();
        assert_eq!(contents, ["character: none"]);
        assert_eq!(app.persona(), None);
    }

    #[test]
    fn a_switch_abandons_replies_the_previous_character_started() {
        let mut app = App::new();
        app.open_characters(cards());
        app.character_move(Direction::Down);
        assert!(!app.pick_character(), "Lone steps to her scenarios");
        app.character_move(Direction::Down);
        assert!(app.pick_character()); // Lone: one reply settled, no wipe pending

        app.begin(RequestId(7), "prompt".to_string());
        app.append_delta(RequestId(7), "half an answer");
        app.begin(RequestId(8), "prompt".to_string()); // queued behind it, not dispatched yet
        let generation = app.compactions();

        app.open_characters(cards());
        walk(&mut app, 2); // to Solo
        assert!(app.pick_character());

        assert!(app.partials().is_empty());
        assert_eq!(app.partials().len(), 0);
        assert!(
            !app.is_pending(RequestId(7)) && !app.is_pending(RequestId(8)),
            "late messages from the abandoned requests are ignored"
        );
        assert_eq!(
            app.apply_recap(generation, "stale recap".to_string(), 2),
            0,
            "a recap being built from the erased turns is dropped, not applied"
        );
    }

    #[test]
    fn character_screen_keys_do_nothing_while_it_is_closed() {
        let mut app = App::new();
        app.character_move(Direction::Down);
        app.character_back();

        assert!(!app.pick_character());
        assert!(app.persona().is_none());
        assert!(app.messages.is_empty());
    }

    #[test]
    fn a_card_carrying_art_composes_a_persona_with_a_portrait() {
        let mut with_art = card("Solo", &[]);
        with_art.art = Some(one_pixel_png());

        let mut app = App::new();
        app.open_characters(vec![with_art]);
        app.character_move(Direction::Down);
        assert!(app.pick_character());

        assert!(
            app.persona_portrait().is_some(),
            "the portrait rides with the persona the screen committed",
        );
        assert!(
            app.persona_card()
                .expect("the card rides with it too")
                .art
                .is_none(),
            "and the persona holds the reduced portrait, not a second copy of its bytes",
        );
    }

    #[test]
    fn a_card_with_no_art_or_with_undecodable_art_has_no_portrait() {
        let mut corrupt = card("Solo", &[]);
        corrupt.art = Some(b"not a PNG at all".to_vec());

        for character in [card("Solo", &[]), corrupt] {
            let mut app = App::new();
            app.open_characters(vec![character]);
            app.character_move(Direction::Down);
            assert!(app.pick_character());

            assert_eq!(
                app.persona().as_deref(),
                Some("You are Solo."),
                "the persona is composed the same either way",
            );
            assert!(
                app.persona_portrait().is_none(),
                "no art, and art that will not decode, are both simply no portrait",
            );
        }
    }

    #[test]
    fn the_help_screen_opens_at_the_first_line_and_scrolls_like_the_persona() {
        let mut app = App::new();
        app.set_viewport_height(20);
        app.open_help();
        assert_eq!(app.help_screen().map(|screen| screen.offset()), Some(0));

        app.help_scroll_line(Direction::Down);
        assert_eq!(
            app.help_screen().map(|screen| screen.offset()),
            Some(1),
            "an arrow moves one line",
        );
        app.help_scroll_page(Direction::Down);
        assert_eq!(
            app.help_screen().map(|screen| screen.offset()),
            Some(11),
            "a page is half the viewport the loop recorded",
        );

        app.help_home();
        assert_eq!(app.help_screen().map(|screen| screen.offset()), Some(0));
        app.help_scroll_line(Direction::Up);
        assert_eq!(
            app.help_screen().map(|screen| screen.offset()),
            Some(0),
            "the first line stops the view",
        );
    }

    #[test]
    fn reopening_the_help_screen_starts_over_at_the_first_line() {
        let mut app = App::new();
        app.open_help();
        app.help_scroll_line(Direction::Down);
        app.close_help();
        assert!(app.help_screen().is_none());

        app.open_help();
        assert_eq!(app.help_screen().map(|screen| screen.offset()), Some(0));
    }

    #[test]
    fn the_persona_screen_opens_at_the_first_line_and_stops_at_it() {
        let mut app = App::new();
        app.set_viewport_height(20);
        app.open_persona();
        assert_eq!(app.persona_screen().map(|screen| screen.offset()), Some(0));

        app.persona_scroll_line(Direction::Down);
        assert_eq!(
            app.persona_screen().map(|screen| screen.offset()),
            Some(1),
            "an arrow moves one line",
        );

        app.persona_scroll_page(Direction::Down);
        assert_eq!(
            app.persona_screen().map(|screen| screen.offset()),
            Some(11),
            "a page is half the viewport the loop recorded, as in the history",
        );

        app.persona_home();
        assert_eq!(app.persona_screen().map(|screen| screen.offset()), Some(0));
        app.persona_scroll_line(Direction::Up);
        assert_eq!(
            app.persona_screen().map(|screen| screen.offset()),
            Some(0),
            "the first line stops the view",
        );
    }

    #[test]
    fn the_persona_screen_reads_the_card_in_play_and_changes_nothing() {
        let mut app = App::new();
        app.open_characters(cards());
        walk(&mut app, 1);
        assert!(!app.pick_character(), "Lone steps to her scenarios");
        assert!(app.pick_character(), "and her (none) row commits her");
        let notices = app.messages.len();

        app.open_persona();
        app.persona_scroll_page(Direction::Down);
        app.close_persona();

        assert_eq!(app.character_name(), Some("Lone"), "still in play");
        assert!(app.persona_screen().is_none(), "and closed");
        assert_eq!(
            app.messages.len(),
            notices,
            "looking at a character leaves no notice and no state to commit",
        );

        app.persona_scroll_page(Direction::Down);
        app.persona_home();
        assert!(
            app.persona_screen().is_none(),
            "keys meant for a closed screen change nothing",
        );
    }

    #[test]
    fn the_persona_screen_shows_the_card_and_the_scenario_it_chosen() {
        let mut app = App::new();
        app.open_characters(cards());
        walk(&mut app, 2);
        assert!(
            !app.pick_character(),
            "two scenarios step to their list first"
        );
        walk(&mut app, 1);
        assert!(app.pick_character());

        let card = app.persona_card().expect("a card is in play");
        assert_eq!(card.name, "Aurelia");
        assert_eq!(card.scenarios.len(), 2, "the list the screen has to show");
        assert_eq!(
            app.persona_scenario(),
            Some("First story."),
            "the scenario the picker chose is the one in play",
        );
    }
}
