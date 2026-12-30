mod agent;
mod app;
mod character;
mod config;
mod file;
mod lang;
mod portrait;
mod session;
mod theme;
mod ui;

use std::collections::{BTreeMap, HashMap};
use std::error::Error;
use std::io::{self, IsTerminal};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering as AtomicOrdering};
use std::time::Instant;

use crossterm::event::{
    DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste, Event, EventStream, KeyCode,
    KeyEvent, KeyEventKind, KeyModifiers, KeyboardEnhancementFlags, MouseEvent, MouseEventKind,
    PopKeyboardEnhancementFlags, PushKeyboardEnhancementFlags,
};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use futures::{Stream, StreamExt};
use ratatui::Terminal;
use ratatui::backend::{Backend, CrosstermBackend};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;

use crate::agent::{Agent, AgentChunk, AgentError, FinishReason, Usage, retry_notice};
use crate::app::{
    App, Applied, CharacterChange, ConfigChange, KEEP_RECENT, Message, Part, Persona, PromptAnchor,
    RecapGeneration, RequestId, Role, Submit, estimate_tokens, keep_split, plan_keep, prompt_cost,
    recap_available, reply_has_content, should_compact, summary_reserve, trim_oversized_request,
};
use crate::config::{Config, Direction};

/// Rows the terminal spends outside the history viewport: the three-row input
/// block, the one-row footer, and the history block's two border rows.
const CHROME_ROWS: u16 = 6;

/// History rows a terminal of `rows` rows leaves over the chrome, never below zero.
#[must_use]
fn history_rows(rows: u16) -> u16 {
    rows.saturating_sub(CHROME_ROWS)
}

/// The history viewport with a composer of `input_rows` bordered rows. The footer
/// and the history block's two borders account for the remaining three rows.
#[must_use]
fn history_rows_with_input(rows: u16, input_rows: u16) -> u16 {
    if input_rows == 3 {
        return history_rows(rows);
    }
    rows.saturating_sub(input_rows).saturating_sub(3)
}

fn update_viewport(app: &mut App, width: u16, height: u16) {
    let input_rows = ui::input_height(app, width);
    app.set_viewport_height(history_rows_with_input(height, input_rows));
}

/// One message from a spawned reply task to the event loop.
enum AgentReply {
    /// A streamed text delta for request `id`.
    Delta {
        id: RequestId,
        text: String,
        epoch: u64,
    },
    /// The reply for `id` is complete: the concatenated text or the first error,
    /// the typed parts it carried, plus the token usage the server reported for
    /// the request.
    Finished {
        id: RequestId,
        result: Result<String, AgentError>,
        parts: Vec<Part>,
        usage: Option<Usage>,
        epoch: u64,
    },
    /// A recap of the `replaced` conversation entries the snapshot started with,
    /// valid only while `generation` is still the app's compaction count; the loop
    /// compacts its own state with it.
    Compacted {
        summary: String,
        replaced: usize,
        generation: RecapGeneration,
        epoch: u64,
    },
    /// The context window the endpoint reported for the model in use, from the probe that
    /// follows a backend being built. It says what a request may cost before the server
    /// refuses it, which is the ceiling a recap has to fit inside. `epoch` names the
    /// backend it answered for, so a probe overtaken by a settings change is dropped.
    Window { tokens: usize, epoch: u64 },
    /// A localized visible notice for a completion finish reason. It is scoped to the
    /// backend epoch just like usage and context-window updates.
    Notice { text: String, epoch: u64 },
}

/// The prompt pieces a candidate backend needs. Keeping them together makes it
/// possible to compare a scanned Me card before installing either half of the pair.
type PromptParts = (Option<String>, Option<String>, Option<String>);

/// Why a directory scan was requested. A picker scan also opens the F3 screen; a
/// profile scan only refreshes the Me card and, when its prompt changed, the agent.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ScanPurpose {
    Picker,
    Profile,
}

/// One completed blocking scan, tagged so a result from an older request cannot
/// overwrite a newer picker or profile.
struct ScanReply {
    generation: u64,
    dir: PathBuf,
    purpose: ScanPurpose,
    result: Result<character::CardScan, String>,
}

/// What a key press asked the loop to do beyond updating the app state.
enum KeyOutcome {
    /// A user turn was recorded, carrying the text it recorded; dispatch it when the
    /// reply ahead of it finishes.
    Send(String),
    /// The settings changed, so the next request needs a backend built from the pending
    /// draft before the live pair is replaced.
    Reconfigure(ConfigChange),
    /// A local-only settings change (portrait or session/export paths): install the
    /// config without rebuilding the backend.
    Settings(ConfigChange),
    /// A language switch needs a fresh conversation after its candidate backend exists.
    FreshConfig(ConfigChange),
    /// A character pick needs a fresh conversation after its candidate backend exists;
    /// the payload is the candidate persona (`None` for `(none)`).
    FreshConversation(Option<Box<Persona>>),
    /// F3 was pressed with the feature on: the loop scans the character directory and
    /// opens the screen on what it finds.
    OpenCharacters,
    /// Stop the reply being generated.
    Cancel,
    /// Ctrl-E was pressed: export the committed conversation to the configured
    /// Markdown path, from any screen like the other global commands.
    Export,
}

/// The event loop's session-persistence state: the session path in force and the flags
/// that keep a rejected load or a failed write from repeating its notice. `App` stays
/// I/O-free; this is where the configured session path is read and where the committed
/// history is written to disk, and nowhere else.
struct SessionState {
    /// The session path this run is saving to; blank disables persistence.
    path: String,
    /// Set when the startup load was rejected: persistence stays off for the run and
    /// the rejected file is never touched again.
    disabled: bool,
    /// Set once a write fails so its notice shows once, until a later write succeeds
    /// or the path changes.
    write_failed: bool,
    /// The paths this run has created or written, so a mid-run change back to one of
    /// them resumes instead of pausing on a file the run itself owns.
    owned: Vec<String>,
    /// The occupied path a pause was announced for, so the notice shows once per path.
    paused_path: Option<String>,
    /// The aliasing path a collision notice was announced for, once per path.
    collision_path: Option<String>,
}

impl SessionState {
    /// Read the session file at startup: restore a valid v1 conversation into the app,
    /// or reject a malformed, unknown-version, or invalid-role file with a notice and
    /// leave it untouched. A blank or missing path is a fresh start that creates the
    /// file only on the first saved mutation.
    fn load(app: &mut App) -> Self {
        let path = app.config().session_file.trim().to_string();
        let mut state = Self {
            path: path.clone(),
            disabled: false,
            write_failed: false,
            owned: Vec::new(),
            paused_path: None,
            collision_path: None,
        };
        if path.is_empty() {
            return state;
        }
        match session::load(&path) {
            Ok(Some(stored)) => {
                for message in stored {
                    let label = message.label.clone();
                    if let Ok(message) = message.restore()
                        && !matches!(message.role, Role::System)
                    {
                        app.push_restored(message, label);
                    }
                }
                state.owned.push(path);
            }
            Ok(None) => {}
            Err(error) => {
                state.disabled = true;
                let reason = error.to_string();
                app.push_message(
                    Role::System,
                    lang::fill(app.texts().notice_session_rejected, &[&reason]),
                );
            }
        }
        state
    }

    /// Save the committed history after a mutation that changed it. A rejected load has
    /// already disabled persistence; a blank path saves nothing; a target holding bytes
    /// this run did not write is never overwritten, only announced.
    fn save(&mut self, app: &mut App) {
        if self.disabled {
            return;
        }
        let path = app.config().session_file.trim().to_string();
        if path.is_empty() {
            self.paused_path = None;
            self.collision_path = None;
            self.write_failed = false;
            self.path.clear();
            return;
        }
        // A change of path gets a fresh chance to announce a failure or a pause.
        if path != self.path {
            self.write_failed = false;
            self.paused_path = None;
            self.collision_path = None;
            self.path = path.clone();
        }
        let collides =
            crate::config::session_export_paths_collide(&path, app.config().export_file.trim());
        if collides {
            if self.collision_path.is_none() {
                self.collision_path = Some(path);
                app.push_message(Role::System, app.texts().notice_session_export_collision);
            }
            return;
        }
        self.collision_path = None;
        if !self.owned.contains(&path) && target_is_occupied(&path) {
            if self.paused_path.is_none() {
                self.paused_path = Some(path.clone());
                app.push_message(Role::System, app.texts().notice_session_path_paused);
            }
            return;
        }
        let messages = capture_session(app);
        match session::save(&path, &messages) {
            Ok(()) => {
                self.write_failed = false;
                if !self.owned.contains(&path) {
                    self.owned.push(path);
                }
            }
            Err(error) if !self.write_failed => {
                self.write_failed = true;
                let reason = error.to_string();
                app.push_message(
                    Role::System,
                    lang::fill(app.texts().notice_session_write_failed, &[&reason]),
                );
            }
            Err(_) => {}
        }
    }
}

/// Whether `path` already holds a non-empty file — the check that keeps a mid-run path
/// change from overwriting a conversation this run did not write.
fn target_is_occupied(path: &str) -> bool {
    std::fs::metadata(path).is_ok_and(|metadata| metadata.len() > 0)
}

/// Capture the committed history for the session file and the Markdown export: each
/// message with the actor label it was committed under. Conversation data only — never
/// a setting, a persona, a character, or the API key.
fn capture_session(app: &App) -> Vec<session::SessionMessage> {
    let secret = app.config().api_key.as_str();
    app.messages
        .iter()
        .zip(app.message_metadata())
        .filter(|(message, _)| !matches!(message.role, Role::System))
        .map(|(message, meta)| {
            if secret.is_empty() {
                session::SessionMessage::capture(message, meta.label.as_deref())
            } else {
                session::SessionMessage::capture_redacted(message, meta.label.as_deref(), secret)
            }
        })
        .collect()
}

/// Ctrl-E: write the committed conversation to the configured Markdown path, or say so
/// when no export path is set. The export is conversation data only and never a key.
fn export_session(app: &mut App) {
    let path = app.config().export_file.trim().to_string();
    let session_path = app.config().session_file.trim().to_string();
    if path.is_empty() {
        app.push_message(Role::System, app.texts().notice_export_unset);
        return;
    }
    let texts = app.texts();
    let messages = capture_session(app);
    if let Err(error) = session::export_with_session(&path, &session_path, &messages, texts) {
        let notice = match error {
            session::SessionError::PathCollision => {
                texts.notice_session_export_collision.to_string()
            }
            other => lang::fill(texts.notice_export_failed, &[&other.to_string()]),
        };
        app.push_message(Role::System, notice);
    }
}

/// Terminal modes whose setup was attempted or whose defensive cleanup is needed.
/// The panic hook and `Drop` can both run during unwind, so taking this mask makes
/// cleanup one-shot and avoids duplicate cleanup writes.
const TERMINAL_RAW: u8 = 1 << 0;
const TERMINAL_ALTERNATE: u8 = 1 << 1;
const TERMINAL_MOUSE: u8 = 1 << 2;
const TERMINAL_BRACKETED_PASTE: u8 = 1 << 3;
const TERMINAL_KEYBOARD: u8 = 1 << 4;
static TERMINAL_MODES: AtomicU8 = AtomicU8::new(0);

/// Returns the terminal to its normal state when dropped, covering the normal,
/// error, and panic-unwind exit paths.
struct TerminalGuard;

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        restore_terminal();
    }
}

/// Restore every terminal mode in reverse setup order. Cleanup is deliberately
/// best-effort: it also runs during panic unwind, when no error can be reported to
/// the caller, and a missing optional mode must not strand the other modes.
/// Write the ANSI-mode cleanup commands in reverse setup order. Keeping the writer
/// generic lets the cleanup contract be tested without touching the session terminal.
fn restore_terminal_modes<W: io::Write>(stdout: &mut W, modes: u8) {
    if modes & TERMINAL_KEYBOARD != 0
        && let Err(error) = execute!(stdout, PopKeyboardEnhancementFlags)
    {
        eprintln!("warning: could not pop keyboard enhancement flags: {error}");
    }
    if modes & TERMINAL_BRACKETED_PASTE != 0
        && let Err(error) = execute!(stdout, DisableBracketedPaste)
    {
        eprintln!("warning: could not disable bracketed paste: {error}");
    }
    if modes & TERMINAL_MOUSE != 0
        && let Err(error) = execute!(stdout, DisableMouseCapture)
    {
        eprintln!("warning: could not disable mouse capture: {error}");
    }
    if modes & TERMINAL_ALTERNATE != 0
        && let Err(error) = execute!(stdout, LeaveAlternateScreen)
    {
        eprintln!("warning: could not leave alternate screen: {error}");
    }
}

fn restore_terminal() {
    let modes = TERMINAL_MODES.swap(0, AtomicOrdering::AcqRel);
    let mut stdout = io::stdout();
    restore_terminal_modes(&mut stdout, modes);
    // Raw mode is process-global rather than a writer command, so it stays here.
    if modes & TERMINAL_RAW != 0
        && let Err(error) = disable_raw_mode()
    {
        eprintln!("warning: could not disable raw mode: {error}");
    }
}

/// Install a panic hook that restores the terminal before the panic is printed. Only
/// the loop thread owns the terminal; a reply task that panics must leave the screen
/// alone — the loop turns that panic into a system notice.
fn install_panic_hook() {
    let loop_thread = std::thread::current().id();
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        // Restore first so the panic message lands on the normal screen.
        if std::thread::current().id() == loop_thread {
            restore_terminal();
        }
        default_hook(info);
    }));
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    install_panic_hook();
    run().await
}

async fn run() -> Result<(), Box<dyn Error>> {
    let mut config = match Config::from_env() {
        Ok(config) => config,
        Err(error) => {
            let locale = lang::system_locale();
            let language = lang::Lang::Auto.resolve(locale.as_deref());
            eprintln!("d-persona: {}", error.message(lang::texts(language)));
            std::process::exit(1);
        }
    };
    seed_characters_dir(&mut config, Path::new("."));

    let mut app = App::new();
    app.set_config(config);
    confirm_characters_dir(&mut app);
    // The user's own card is read before the agent is built, not after: the profile rides
    // inside the agent, so an agent built first would answer the whole first stretch of a
    // run as though there were no Me card — even though the app already has it.
    load_self_card(&mut app).await;
    let (agent, startup_note) =
        agent::build_agent(app.config(), None, None, app.self_profile().as_deref())?;
    if let Some(note) = startup_note {
        app.push_message(Role::System, note);
    }

    // crossterm reads events from stdin, so a non-tty stdin has nothing to drive
    // the UI with. Probing before the guard exists and before raw mode is enabled
    // keeps the no-TTY exit free of the guard's stray LeaveAlternateScreen and
    // cleanup warnings.
    if !io::stdin().is_terminal() {
        eprintln!("d-persona: run this in a terminal");
        std::process::exit(1);
    }

    // The guard is created before the terminal is touched so a partial init is
    // undone on every exit path.
    let _guard = TerminalGuard;
    let mut terminal = init_terminal()?;
    event_loop(&mut terminal, &mut app, agent, EventStream::new()).await
}

/// Write the ANSI terminal modes without constructing the ratatui backend. The mode
/// mask is supplied separately so setup can be tested with an in-memory writer instead
/// of a tty.
fn write_terminal_setup<W: io::Write>(stdout: &mut W, modes: &AtomicU8) -> io::Result<()> {
    modes.fetch_or(TERMINAL_ALTERNATE, AtomicOrdering::AcqRel);
    execute!(stdout, EnterAlternateScreen)?;

    // Mouse capture is deliberately disabled: any-event SGR motion reports can
    // flood the input stream, delay keyboard/resize handling, and leak into the
    // shell after exit. Keep the cleanup bit so a pre-existing mouse mode is
    // still disabled by TerminalGuard.
    modes.fetch_or(TERMINAL_MOUSE, AtomicOrdering::AcqRel);

    modes.fetch_or(TERMINAL_BRACKETED_PASTE, AtomicOrdering::AcqRel);
    let _ = execute!(stdout, EnableBracketedPaste);
    // The enhanced keyboard protocol is best-effort: Ctrl-J remains the portable
    // newline even on terminals that ignore the push command.
    modes.fetch_or(TERMINAL_KEYBOARD, AtomicOrdering::AcqRel);
    let _ = execute!(
        stdout,
        PushKeyboardEnhancementFlags(KeyboardEnhancementFlags::DISAMBIGUATE_ESCAPE_CODES)
    );
    Ok(())
}

fn init_terminal() -> io::Result<Terminal<CrosstermBackend<io::Stdout>>> {
    TERMINAL_MODES.store(0, AtomicOrdering::Release);
    TERMINAL_MODES.fetch_or(TERMINAL_RAW, AtomicOrdering::AcqRel);
    enable_raw_mode()?;
    let mut stdout = io::stdout();
    write_terminal_setup(&mut stdout, &TERMINAL_MODES)?;
    Terminal::new(CrosstermBackend::new(stdout))
}

/// Build a candidate agent from a config without installing any app state. Prompt
/// macros use the pending config's names while the existing cards supply their text.
fn build_agent_parts(
    config: &Config,
    parts: PromptParts,
) -> Result<(Arc<dyn Agent>, Option<String>), AgentError> {
    let (persona, post_history, self_profile) = parts;
    agent::build_agent(
        config,
        persona.as_deref(),
        post_history.as_deref(),
        self_profile.as_deref(),
    )
}

fn build_agent_for(
    app: &App,
    config: &Config,
) -> Result<(Arc<dyn Agent>, Option<String>), AgentError> {
    build_agent_parts(config, app.prompt_parts_for_config(config))
}

/// Install a scanned Me card and rebuild only when its request prompt changed. The
/// candidate is built before `set_self_card` and `prompt_changed`, so a build error
/// leaves the old card, agent, epoch, anchor, history, and metrics in place.
fn refresh_profile(app: &mut App, agent: &mut Arc<dyn Agent>, card: Option<character::Character>) {
    refresh_profile_with(app, agent, card, build_agent_parts);
}

/// The testable form of the profile handoff: the builder is injected so the regression
/// can observe the exact candidate prompt without a network endpoint.
fn refresh_profile_with<F>(
    app: &mut App,
    agent: &mut Arc<dyn Agent>,
    card: Option<character::Character>,
    build: F,
) where
    F: FnOnce(&Config, PromptParts) -> Result<(Arc<dyn Agent>, Option<String>), AgentError>,
{
    let config = app.config().clone();
    let previous = app.prompt_parts_for_config(&config);
    let candidate = app.prompt_parts_for_card(&config, card.as_ref());
    if previous == candidate {
        // Art and path can change without changing the prompt; that is render-only.
        app.set_self_card(card);
        return;
    }
    match build(&config, candidate) {
        Ok((rebuilt, _placeholder_note)) => {
            app.set_self_card(card);
            app.prompt_changed();
            *agent = rebuilt;
        }
        Err(error) => app.push_message(
            Role::System,
            lang::fill(app.texts().loop_agent_error, &[&error]),
        ),
    }
}

/// Runs one character-directory scan off the event loop. Production uses the real
/// filesystem scan; a test can substitute a gated scan to prove the loop stays responsive.
type ScanRunner = Arc<dyn Fn(&Path) -> character::CardScan + Send + Sync>;

fn default_scan_runner() -> ScanRunner {
    Arc::new(character::scan_characters)
}

async fn event_loop<B, S>(
    terminal: &mut Terminal<B>,
    app: &mut App,
    agent: Arc<dyn Agent>,
    events: S,
) -> Result<(), Box<dyn Error>>
where
    B: Backend,
    B::Error: 'static,
    S: Stream<Item = io::Result<Event>> + Unpin,
{
    event_loop_inner(
        terminal,
        app,
        agent,
        events,
        default_scan_runner(),
        None,
        None,
    )
    .await
}

/// Test-only companion that tells a driven event stream when a scan has been applied.
/// Production callers use [`event_loop`], which has no observer.
#[cfg(test)]
async fn event_loop_with_scan_notifications<B, S>(
    terminal: &mut Terminal<B>,
    app: &mut App,
    agent: Arc<dyn Agent>,
    events: S,
    notifications: mpsc::Sender<()>,
) -> Result<(), Box<dyn Error>>
where
    B: Backend,
    B::Error: 'static,
    S: Stream<Item = io::Result<Event>> + Unpin,
{
    event_loop_inner(
        terminal,
        app,
        agent,
        events,
        default_scan_runner(),
        Some(notifications),
        None,
    )
    .await
}

/// Test-only companion for observing both scan application and a finalized reply.
#[cfg(test)]
async fn event_loop_with_scan_and_reply_notifications<B, S>(
    terminal: &mut Terminal<B>,
    app: &mut App,
    agent: Arc<dyn Agent>,
    events: S,
    scan: ScanRunner,
    scan_notifications: mpsc::Sender<()>,
    reply_notifications: mpsc::Sender<()>,
) -> Result<(), Box<dyn Error>>
where
    B: Backend,
    B::Error: 'static,
    S: Stream<Item = io::Result<Event>> + Unpin,
{
    event_loop_inner(
        terminal,
        app,
        agent,
        events,
        scan,
        Some(scan_notifications),
        Some(reply_notifications),
    )
    .await
}

async fn event_loop_inner<B, S>(
    terminal: &mut Terminal<B>,
    app: &mut App,
    mut agent: Arc<dyn Agent>,
    mut events: S,
    scan: ScanRunner,
    scan_notifications: Option<mpsc::Sender<()>>,
    reply_notifications: Option<mpsc::Sender<()>>,
) -> Result<(), Box<dyn Error>>
where
    B: Backend,
    B::Error: 'static,
    S: Stream<Item = io::Result<Event>> + Unpin,
{
    let mut session = SessionState::load(app);
    let (tx, mut rx) = mpsc::channel::<AgentReply>(256);
    let (scan_tx, mut scan_rx) = mpsc::channel::<ScanReply>(16);
    let mut scan_generation = 0_u64;
    let mut scan_tasks = HashMap::new();
    probe_window(app, &tx);
    let mut next_id: u64 = 0;
    // One request at a time, in submission order: a send recorded while a reply is
    // streaming waits in the app's queue, so answers cannot land out of order and a recap
    // cannot race another request. Dispatching a send is what records its user turn, so
    // the request never carries a message queued after it.
    let mut active_id: Option<RequestId> = None;
    let mut active_task: Option<JoinHandle<()>> = None;
    // Read only while active_id is Some; dispatch always refreshes it with the task.
    let mut active_epoch = 0_u64;

    terminal.draw(|frame| ui::render(app, frame, Instant::now()))?;

    // The terminal size is read once here instead of once per pass: resize events
    // keep it current, so polling would pay an ioctl on every keystroke. Input
    // height still changes as the composer grows, and is refreshed at each draw.
    let mut terminal_width = 0;
    let mut terminal_height = 0;
    if let Ok(size) = terminal.size() {
        terminal_width = size.width;
        terminal_height = size.height;
        update_viewport(app, terminal_width, terminal_height);
    }
    terminal.draw(|frame| ui::render(app, frame, Instant::now()))?;

    while !app.quit {
        tokio::select! {
            maybe_event = events.next() => {
                let Some(result) = maybe_event else { break; };
                match result {
                    Ok(Event::Key(key)) if key.kind == KeyEventKind::Press => {
                        // A committed configuration change lands here after the app state and
                        // its notice were updated: only the backend has to follow. A reply in
                        // flight keeps the backend it started with.
                        match handle_key(app, key) {
                            Some(KeyOutcome::Send(prompt)) => {
                                let id = RequestId(next_id);
                                next_id += 1;
                                app.queue_send(id, prompt);
                            }
                            Some(KeyOutcome::Reconfigure(change)) => {
                                // Build first. A failed candidate leaves the live config,
                                // agent, epoch, history, and in-flight reply untouched.
                                let entered_echo = app.config().endpoint_configured()
                                    && !change.config.endpoint_configured();
                                let session_path_changed =
                                    app.config().session_file != change.config.session_file;
                                match build_agent_for(app, &change.config) {
                                    Ok((rebuilt, placeholder_note)) => {
                                        agent = rebuilt;
                                        app.commit_config(change);
                                        if entered_echo
                                            && let Some(note) = placeholder_note
                                        {
                                            app.push_message(Role::System, note);
                                        }
                                        if session_path_changed {
                                            session.save(app);
                                        }
                                        refresh_character_directory(
                                            app,
                                            &mut agent,
                                            &mut scan_generation,
                                            &mut scan_tasks,
                                            &scan_tx,
                                            &scan,
                                        );
                                        probe_window(app, &tx);
                                    }
                                    Err(error) => app.push_message(
                                        Role::System,
                                        lang::fill(app.texts().loop_agent_error, &[&error]),
                                    ),
                                }
                            }
                            Some(KeyOutcome::Settings(change)) => {
                                let session_path_changed =
                                    app.config().session_file != change.config.session_file;
                                app.commit_config(change);
                                if session_path_changed {
                                    session.save(app);
                                }
                            }
                            Some(KeyOutcome::FreshConfig(change)) => {
                                let entered_echo = app.config().endpoint_configured()
                                    && !change.config.endpoint_configured();
                                match build_agent_for(app, &change.config) {
                                    Ok((rebuilt, placeholder_note)) => {
                                        // Do not abandon the old request until the new
                                        // backend has been built successfully.
                                        if let Some(task) = active_task.take() {
                                            task.abort();
                                        }
                                        active_id = None;
                                        agent = rebuilt;
                                        app.commit_config(change);
                                        if entered_echo
                                            && let Some(note) = placeholder_note
                                        {
                                            app.push_message(Role::System, note);
                                        }
                                        session.save(app);
                                        refresh_character_directory(
                                            app,
                                            &mut agent,
                                            &mut scan_generation,
                                            &mut scan_tasks,
                                            &scan_tx,
                                            &scan,
                                        );
                                        probe_window(app, &tx);
                                    }
                                    Err(error) => app.push_message(
                                        Role::System,
                                        lang::fill(app.texts().loop_agent_error, &[&error]),
                                    ),
                                }
                            }
                            Some(KeyOutcome::OpenCharacters) => {
                                // The scan lives here, not in `handle_key`, so the screen
                                // always lists the cards on disk when it opens — including
                                // any added since the run started. The blocking read is
                                // tracked and its result arrives through `select!`; input
                                // and reply messages continue to be polled meanwhile.
                                if let Some(dir) = app.characters_dir().map(PathBuf::from) {
                                    request_scan(
                                        dir,
                                        ScanPurpose::Picker,
                                        &mut scan_generation,
                                        &mut scan_tasks,
                                        &scan_tx,
                                        &scan,
                                    );
                                }
                            }
                            Some(KeyOutcome::FreshConversation(persona)) => {
                                // The picker has resolved a candidate without mutating
                                // App. Build its backend first; only then install the
                                // persona and wipe the old conversation.
                                let config = app.config().clone();
                                let parts =
                                    app.prompt_parts_for_persona(&config, persona.as_deref());
                                match build_agent_parts(&config, parts) {
                                    Ok((rebuilt, _placeholder_note)) => {
                                        if let Some(task) = active_task.take() {
                                            task.abort();
                                        }
                                        active_id = None;
                                        agent = rebuilt;
                                        app.commit_character(persona.map(|persona| *persona));
                                        // The history wipe in commit_character must also
                                        // fence replies from the previous character.
                                        app.prompt_changed();
                                        session.save(app);
                                        refresh_character_directory(
                                            app,
                                            &mut agent,
                                            &mut scan_generation,
                                            &mut scan_tasks,
                                            &scan_tx,
                                            &scan,
                                        );
                                        probe_window(app, &tx);
                                    }
                                    Err(error) => app.push_message(
                                        Role::System,
                                        lang::fill(app.texts().loop_agent_error, &[&error]),
                                    ),
                                }
                            }
                            Some(KeyOutcome::Cancel) => {
                                if let Some(task) = active_task.take() {
                                    task.abort();
                                }
                                if let Some(id) = active_id.take() {
                                    app.cancel(id);
                                    session.save(app);
                                }
                            }
                            Some(KeyOutcome::Export) => {
                                export_session(app);
                            }
                            None => {}
                        }
                    }
                    Ok(Event::Mouse(mouse)) => handle_mouse(app, mouse),
                    Ok(Event::Paste(text)) => handle_paste(app, &text),
                    Ok(Event::Resize(width, height)) => {
                        terminal_width = width;
                        terminal_height = height;
                        update_viewport(app, terminal_width, terminal_height);
                    }
                    Ok(_) => {}
                    Err(error) => app.push_message(
                        Role::System,
                        lang::fill(app.texts().input_error, &[&error]),
                    ),
                }
            }
            maybe_scan = scan_rx.recv() => {
                if let Some(scan) = maybe_scan {
                    let current = apply_scan_if_current(
                        app,
                        &mut agent,
                        scan,
                        scan_generation,
                        &mut scan_tasks,
                    );
                    if current
                        && let Some(notifications) = scan_notifications.as_ref()
                    {
                        let _ = notifications.try_send(());
                    }
                }
            }
            Some(reply) = rx.recv() => {
                let mut active_finished = active_id
                    .is_some_and(|id| finished_id(&reply) == Some(id));
                let mut compacted = apply_reply(app, reply);
                // Drain everything already queued so a burst of deltas redraws once.
                while let Ok(next) = rx.try_recv() {
                    active_finished |= active_id
                        .is_some_and(|id| finished_id(&next) == Some(id));
                    compacted |= apply_reply(app, next);
                }
                if active_finished {
                    active_id = None;
                    active_task = None;
                    if let Some(notifications) = reply_notifications.as_ref() {
                        let _ = notifications.try_send(());
                    }
                }
                if active_finished || compacted {
                    session.save(app);
                }
            }
            // The reply task is supervised: a panic inside it settles that turn as a
            // system error instead of leaving `(waiting...)` on screen forever.
            joined = async {
                match active_task.as_mut() {
                    Some(task) => task.await,
                    None => std::future::pending().await,
                }
            } => {
                // A completed handle must not be polled again; drop it either way.
                active_task = None;
                if let Err(error) = joined
                    && error.is_panic()
                    && let Some(id) = active_id.take()
                {
                    app.finalize_for_epoch(
                        id,
                        Err(AgentError::Task(error.to_string())),
                        Vec::new(),
                        None,
                        active_epoch,
                    );
                    session.save(app);
                }
            }
        }

        if active_id.is_none()
            && let Some(id) = app.dispatch_next()
        {
            active_id = Some(id);
            active_epoch = app.backend_epoch();
            active_task = Some(spawn_reply(app, Arc::clone(&agent), tx.clone(), id));
            session.save(app);
        }
        if terminal_height > 0 {
            update_viewport(app, terminal_width, terminal_height);
        }
        terminal.draw(|frame| ui::render(app, frame, Instant::now()))?;
    }

    for (_, task) in scan_tasks {
        task.abort();
    }
    Ok(())
}

/// What a recap of one turn is asked against, so the recap the budget asks for and the
/// recap forced by a refused request ask the same question the same way.
struct RecapPlan {
    /// The cap on the recap itself: the room a compaction must leave for its own
    /// replacement.
    reserve: usize,
    /// The endpoint's window when it is known, so a transcript too long for it is boxed
    /// rather than refused.
    window: Option<usize>,
    /// The compaction count the recap is built under; the loop drops a recap from an older
    /// one rather than applying it to messages it never described.
    generation: RecapGeneration,
}

/// The recap and the request copy it produced. `announce` is false for a forced
/// recovery: the loop must not commit the summary until the retry has succeeded.
struct RecapOutcome {
    history: Vec<Message>,
    summary: String,
    replaced: usize,
}

/// The request identity and announcement mode shared by proactive and forced recaps.
struct RecapContext {
    id: RequestId,
    epoch: u64,
    announce: bool,
}

/// Recap the turns before `split` and return the history the next request should carry:
/// the recap ahead of the turns it did not replace. A proactive recap is announced
/// immediately; a forced recap is kept private until its retry succeeds. `None` once the
/// recap failed or came back blank — which is also the moment that failure has been
/// reported, so the caller only has to stop.
async fn recap_into(
    agent: &dyn Agent,
    tx: &mpsc::Sender<AgentReply>,
    texts: &lang::Texts,
    history: Vec<Message>,
    split: usize,
    plan: &RecapPlan,
    context: RecapContext,
) -> Option<RecapOutcome> {
    let RecapContext {
        id,
        epoch,
        announce,
    } = context;
    let outcome = agent
        .summarize(history[..split].to_vec(), plan.reserve, plan.window)
        .await;
    for retry in outcome.retries {
        if let Some(text) = retry_notice(&retry, texts)
            && tx.send(AgentReply::Notice { text, epoch }).await.is_err()
        {
            return None;
        }
    }
    let (summary, _usage) = match outcome.result {
        Ok(recap) => recap,
        // The turn fails visibly on a failed recap; the unbounded history would likely be
        // rejected too.
        Err(error) => {
            let reported = AgentError::Summarize(Box::new(error));
            let _ = tx
                .send(AgentReply::Finished {
                    id,
                    result: Err(reported),
                    parts: Vec::new(),
                    usage: None,
                    epoch,
                })
                .await;
            return None;
        }
    };
    if summary.trim().is_empty() {
        let _ = tx
            .send(AgentReply::Finished {
                id,
                result: Err(AgentError::EmptySummary),
                parts: Vec::new(),
                usage: None,
                epoch,
            })
            .await;
        return None;
    }
    if announce
        && tx
            .send(AgentReply::Compacted {
                summary: summary.clone(),
                replaced: split,
                generation: plan.generation,
                epoch,
            })
            .await
            .is_err()
    {
        return None;
    }
    let mut compacted = vec![Message {
        parts: Vec::new(),
        role: Role::Summary,
        content: summary.clone(),
    }];
    compacted.extend_from_slice(&history[split..]);
    Some(RecapOutcome {
        history: compacted,
        summary,
        replaced: split,
    })
}

/// Turns a forced recap keeps verbatim. The request was refused for being too big, so the
/// recap is asked to stand for everything but the newest turn: the piece the retry has to
/// answer, and the one a summary cannot stand in for.
const FORCED_KEEP: usize = 1;

/// Whether a failed request is worth a second attempt behind a forced recap.
///
/// An explicit context-length signature is evidence on its own, except for auth and
/// rate-limit statuses, which never spend a recap. Without that signature, a `400`/`422`
/// needs both the estimated ceiling and structured provider evidence; a status-only
/// fallback is reserved for `413` at the ceiling. A budget is required because the kept
/// tail and the recap's own cap are planned from it.
#[must_use]
fn worth_forcing(
    error: &AgentError,
    limit: Option<usize>,
    history: &[Message],
    anchor: Option<PromptAnchor>,
) -> bool {
    let Some(limit) = limit else {
        return false;
    };
    if !recap_available(limit) {
        return false;
    }
    let status = error.http_status();
    if matches!(status, Some(401 | 403 | 429)) {
        return false;
    }
    if error.is_over_length() {
        return true;
    }
    let at_ceiling = prompt_cost(history, anchor) >= limit;
    match status {
        Some(413) => at_ceiling,
        Some(400 | 422) => at_ceiling && error.has_structured_context_evidence(),
        _ => false,
    }
}

/// Start the background task for one queued request: recap the older turns when the
/// budget asks for it and recap attempts are still open, then stream the reply back to
/// the loop. Once recap attempts are called off the request goes out over budget, which
/// is the only way a session with a summarizer that cannot summarize keeps answering.
fn spawn_reply(
    app: &App,
    agent: Arc<dyn Agent>,
    tx: mpsc::Sender<AgentReply>,
    id: RequestId,
) -> JoinHandle<()> {
    let history = app.history();
    let limit = app.effective_limit();
    let mut generation = app.compactions();
    let anchor = app.prompt_anchor();
    let window = app.context_window();
    let recaps_open = !app.recap_blocked();
    let epoch = app.backend_epoch();
    let texts = app.texts();

    tokio::spawn(async move {
        let mut plan = limit.and_then(|limit| {
            if recap_available(limit) {
                Some(RecapPlan {
                    reserve: summary_reserve(limit),
                    window,
                    generation,
                })
            } else {
                None
            }
        });
        // At the threshold, recap the older turns first: the loop compacts its own
        // state with the recap, and this request goes out behind that same recap.
        let mut history = match (limit, plan.as_ref()) {
            (Some(limit), Some(recap_plan))
                if recaps_open && should_compact(&history, limit, anchor) =>
            {
                let keep = plan_keep(&history, limit, KEEP_RECENT);
                let split = keep_split(&history, keep);
                match recap_into(
                    agent.as_ref(),
                    &tx,
                    texts,
                    history,
                    split,
                    recap_plan,
                    RecapContext {
                        id,
                        epoch,
                        announce: true,
                    },
                )
                .await
                {
                    Some(recap) => {
                        // The loop applies this announcement before it can apply a forced
                        // recap from the same request. Advance the local snapshot so that
                        // second recap describes the history the first one produced.
                        generation = generation.bumped();
                        if let Some(plan) = plan.as_mut() {
                            plan.generation = generation;
                        }
                        recap.history
                    }
                    None => return,
                }
            }
            _ => history,
        };

        // The request itself, with one forced recap in reserve: an endpoint that refuses a
        // request too long for its window is answered by compacting harder and sending once
        // more, and a second refusal is reported exactly as it came. Nothing may have
        // streamed for the retry to be honest, because text already on screen belongs to
        // the attempt that failed.
        let mut forced = false;
        // A forced recap stays in this slot until the retry has produced a non-empty
        // successful reply. Its history copy is already in `history`; the loop's stored
        // messages are not changed until the announcement below.
        let mut pending_forced: Option<(String, usize)> = None;
        let mut request_trimmed = false;
        // What the reply accumulates beside its text, reset per attempt: a failed
        // attempt's reasoning and tool calls are discarded with its text, and only the
        // attempt that settles the request contributes parts.
        let mut acc = String::new();
        let mut reasoning = String::new();
        let mut calls: BTreeMap<usize, ToolCallAcc> = BTreeMap::new();
        let mut problems: Vec<String> = Vec::new();
        let mut parts: Vec<Part> = Vec::new();
        let (result, usage) = 'attempts: loop {
            // A lone oversized turn has no recap split to spend. Trim only this
            // request's cloned history, once, and prove the whole copy fits before
            // sending it. The app's stored messages are not touched.
            if !request_trimmed
                && let Some(limit) = limit
                && estimate_tokens(&history) > limit
                && (plan.is_none()
                    || keep_split(&history, plan_keep(&history, limit, KEEP_RECENT)) == 0)
            {
                let Some(trim) = trim_oversized_request(&history, limit) else {
                    let _ = tx
                        .send(AgentReply::Finished {
                            id,
                            result: Err(AgentError::Response(
                                texts.notice_request_trim_failed.to_string(),
                            )),
                            parts: Vec::new(),
                            usage: None,
                            epoch,
                        })
                        .await;
                    return;
                };
                let notice = lang::fill(texts.notice_request_trimmed, &[&trim.omitted]);
                if tx
                    .send(AgentReply::Notice {
                        text: notice,
                        epoch,
                    })
                    .await
                    .is_err()
                {
                    return;
                }
                history = trim.history;
                request_trimmed = true;
            }
            let mut stream = agent.send(history.clone());
            acc.clear();
            reasoning.clear();
            calls.clear();
            problems.clear();
            parts.clear();
            let mut reported: Option<Usage> = None;
            let failure = loop {
                match stream.next().await {
                    Some(Ok(AgentChunk::Delta(text))) => {
                        acc.push_str(&text);
                        if tx
                            .send(AgentReply::Delta { id, text, epoch })
                            .await
                            .is_err()
                        {
                            return;
                        }
                    }
                    Some(Ok(AgentChunk::Reasoning(text))) => reasoning.push_str(&text),
                    Some(Ok(AgentChunk::ToolCall {
                        index,
                        id,
                        name,
                        arguments,
                    })) => {
                        let call = calls.entry(index).or_default();
                        if call.id.is_empty()
                            && let Some(id) = id
                        {
                            call.id = id;
                        }
                        if call.name.is_empty()
                            && let Some(name) = name
                        {
                            call.name = name;
                        }
                        call.arguments.push_str(&arguments);
                    }
                    Some(Ok(AgentChunk::PartProblem(problem))) => problems.push(problem),
                    Some(Ok(AgentChunk::Usage(measured))) => reported = Some(measured),
                    Some(Ok(AgentChunk::Finish(reason))) => {
                        if let Some(text) = finish_notice(texts, &reason)
                            && tx.send(AgentReply::Notice { text, epoch }).await.is_err()
                        {
                            return;
                        }
                    }
                    Some(Ok(AgentChunk::Retry(outcome))) => {
                        if let Some(text) = retry_notice(&outcome, texts)
                            && tx.send(AgentReply::Notice { text, epoch }).await.is_err()
                        {
                            return;
                        }
                    }
                    // A failed request has no trustworthy measurement.
                    Some(Err(error)) => break Some(error),
                    None => break None,
                }
            };
            let Some(error) = failure else {
                parts = assemble_parts(std::mem::take(&mut reasoning), std::mem::take(&mut calls));
                if reply_has_content(&acc, &parts)
                    && let Some((summary, replaced)) = pending_forced.take()
                    && tx
                        .send(AgentReply::Compacted {
                            summary,
                            replaced,
                            generation,
                            epoch,
                        })
                        .await
                        .is_err()
                {
                    return;
                }
                break (Ok(acc), reported);
            };
            parts.clear();
            if forced || request_trimmed || !acc.trim().is_empty() {
                break (Err(error), None);
            }
            let (Some(limit), Some(plan)) = (limit, plan.as_ref()) else {
                break (Err(error), None);
            };
            let split = keep_split(&history, plan_keep(&history, limit, FORCED_KEEP));
            if split == 0 && estimate_tokens(&history) > limit {
                // The next iteration's request-only fallback is the remaining bounded
                // path, even if recaps are closed or this error is not recap-worthy.
                continue 'attempts;
            }
            if !recaps_open || !worth_forcing(&error, Some(limit), &history, anchor) {
                break (Err(error), None);
            }
            if split == 0 {
                break (Err(error), None);
            }
            let Some(recap) = recap_into(
                agent.as_ref(),
                &tx,
                texts,
                history.clone(),
                split,
                plan,
                RecapContext {
                    id,
                    epoch,
                    announce: false,
                },
            )
            .await
            else {
                return;
            };
            let RecapOutcome {
                history: compacted,
                summary,
                replaced,
            } = recap;
            history = compacted;
            pending_forced = Some((summary, replaced));
            forced = true;
            continue 'attempts;
        };
        // A failed reply contributes no parts: its reasoning and tool calls are discarded
        // with its text. The successful attempt assembled the parts before this point.
        if result.is_ok() && !problems.is_empty() {
            let notice = lang::fill(texts.notice_part_problem, &[&join_problems(problems)]);
            let _ = tx
                .send(AgentReply::Notice {
                    text: notice,
                    epoch,
                })
                .await;
        }
        let _ = tx
            .send(AgentReply::Finished {
                id,
                result,
                parts,
                usage,
                epoch,
            })
            .await;
    })
}

/// One streamed tool call as it accumulates: the first fragment that carries an id
/// or a name wins, and arguments concatenate across fragments.
#[derive(Default)]
struct ToolCallAcc {
    id: String,
    name: String,
    arguments: String,
}

/// Fold the accumulated reasoning and tool-call fragments into the typed parts a
/// committed turn carries: one reasoning part when any reasoning arrived, then one
/// tool-call part per index that gathered any data, in index order.
fn assemble_parts(reasoning: String, calls: BTreeMap<usize, ToolCallAcc>) -> Vec<Part> {
    let mut parts = Vec::new();
    if !reasoning.is_empty() {
        parts.push(Part::Reasoning { text: reasoning });
    }
    for call in calls.values() {
        if call.id.is_empty() && call.name.is_empty() && call.arguments.is_empty() {
            continue;
        }
        parts.push(Part::ToolCall {
            id: call.id.clone(),
            name: call.name.clone(),
            arguments: call.arguments.clone(),
        });
    }
    parts
}

/// The distinct part problems of one reply in arrival order, for the single notice
/// that reply raises.
fn join_problems(problems: Vec<String>) -> String {
    let mut seen: Vec<String> = Vec::new();
    for problem in problems {
        if !seen.contains(&problem) {
            seen.push(problem);
        }
    }
    seen.join("; ")
}

/// Ask the endpoint what context window it serves, letting the answer reach the loop as a
/// reply. Asked only where it can be used: the echo placeholder has no endpoint to ask, and
/// with no budget set nothing is ever compacted, so a window would be a number for nothing.
fn probe_window(app: &App, tx: &mpsc::Sender<AgentReply>) {
    if !app.config().endpoint_configured() || app.context_limit().is_none() {
        return;
    }
    let config = app.config().clone();
    let epoch = app.backend_epoch();
    let tx = tx.clone();
    tokio::spawn(async move {
        if let Ok(reported) = agent::probe_context_window(&config).await {
            // A successful probe with no reported window clears any older value by
            // sending zero; set_context_window stores that as unknown rather than zero.
            let tokens = reported.unwrap_or(0);
            let _ = tx.send(AgentReply::Window { tokens, epoch }).await;
        }
    });
}

fn finished_id(reply: &AgentReply) -> Option<RequestId> {
    match reply {
        AgentReply::Finished { id, .. } => Some(*id),
        AgentReply::Delta { .. }
        | AgentReply::Compacted { .. }
        | AgentReply::Window { .. }
        | AgentReply::Notice { .. } => None,
    }
}

/// Apply one reply message to the app state. Returns whether a compaction actually
/// reshaped the stored history, which is the one mutation the caller must save.
fn apply_reply(app: &mut App, reply: AgentReply) -> bool {
    match reply {
        // Request ids are unique, so a pending partial identifies the request that
        // owns this delta even after a prompt-only backend rebuild.
        AgentReply::Delta { id, text, epoch } => {
            if epoch <= app.backend_epoch() {
                app.append_delta(id, &text);
            }
            false
        }
        AgentReply::Finished {
            id,
            result,
            parts,
            usage,
            epoch,
        } => {
            // A late or duplicate finish (a canceled reply, say) must not move the
            // usage readout or repeat the notice.
            if !app.is_pending(id) {
                return false;
            }
            let current = epoch == app.backend_epoch();
            if current {
                app.record_usage(usage);
            }
            // The visible turn belongs to this request even when its backend is old;
            // `finalize_for_epoch` suppresses every measurement for a stale reply.
            app.finalize_for_epoch(
                id,
                result,
                parts,
                usage.map(|usage| usage.completion_tokens),
                epoch,
            );
            // A stale server figure must not price or annotate the new generation.
            if current
                && let (Some(limit), Some(usage)) = (app.effective_limit(), usage)
                && usage.total_tokens > limit
            {
                app.push_message(
                    Role::System,
                    lang::fill(app.texts().over_budget, &[&usage.total_tokens, &limit]),
                );
            }
            false
        }
        AgentReply::Compacted {
            summary,
            replaced,
            generation,
            epoch,
        } => {
            if epoch == app.backend_epoch() {
                let compacted = app.apply_recap(generation, summary, replaced) > 0;
                if compacted {
                    app.recap_succeeded();
                }
                compacted
            } else {
                false
            }
        }
        AgentReply::Window { tokens, epoch } => {
            // A probe answered for a backend that has since been replaced describes a
            // server no longer in use, so its window prices nothing.
            if epoch == app.backend_epoch() {
                app.set_context_window(tokens);
            }
            false
        }
        AgentReply::Notice { text, epoch } => {
            if epoch == app.backend_epoch() {
                app.push_message(Role::System, text);
            }
            false
        }
    }
}

/// The localized notice for a finish reason that needs one. Other reasons, including
/// `stop` and provider-specific values, are accepted without adding a notice.
fn finish_notice(texts: &lang::Texts, reason: &FinishReason) -> Option<String> {
    match reason {
        FinishReason::Length => Some(texts.notice_finish_length.to_string()),
        FinishReason::ContentFilter => Some(texts.notice_finish_content_filter.to_string()),
        FinishReason::Stop | FinishReason::Other(_) => None,
    }
}

/// A card directory that could not be fully read says so once, in the chat: an empty
/// picker for a mistyped directory, or a picker quietly short one card, is otherwise
/// indistinguishable from a directory the user simply has not filled yet.
fn report_card_scan(app: &mut App, dir: &Path, scan: &character::CardScan) {
    if scan.listing_failed {
        app.push_message(
            Role::System,
            lang::fill(app.texts().chars_unreadable, &[&dir.display()]),
        );
        return;
    }
    if !scan.skipped.is_empty() {
        app.push_message(
            Role::System,
            lang::fill(app.texts().chars_skipped, &[&scan.skipped.join(", ")]),
        );
    }
}

/// The directory names a run looks for in its working directory when no
/// `DP_CHARACTERS_DIR` named one, in the order they win.
const CHARACTER_DIR_NAMES: [&str; 2] = ["agents", "characters"];

/// The first of [`CHARACTER_DIR_NAMES`] that `base` holds as a directory.
fn discovered_characters_dir(base: &Path) -> Option<&'static str> {
    CHARACTER_DIR_NAMES
        .into_iter()
        .find(|name| base.join(name).is_dir())
}

/// Seed the character directory a run starts from: what the environment named, or,
/// when it named nothing, the working directory's own `agents` or `characters`. The
/// result goes into the setting rather than only into the picker, so a found directory
/// shows up on the F2 row where it can be seen and changed, and the confirmation every
/// other commit gets applies to it too.
fn seed_characters_dir(config: &mut Config, base: &Path) {
    if !config.characters_dir.is_empty() {
        return;
    }
    if let Some(found) = discovered_characters_dir(base) {
        config.characters_dir = found.to_string();
    }
}

/// Start one tracked directory scan. The blocking read stays on Tokio's blocking
/// pool, but the event loop receives its result through `scan_rx` in `select!`; it
/// never awaits the scan inline. A new request advances the generation, making every
/// older result a no-op when it arrives.
fn request_scan(
    dir: PathBuf,
    purpose: ScanPurpose,
    generation: &mut u64,
    tasks: &mut HashMap<u64, JoinHandle<()>>,
    tx: &mpsc::Sender<ScanReply>,
    scan: &ScanRunner,
) {
    *generation = generation.wrapping_add(1);
    let id = *generation;
    let scan_dir = dir.clone();
    let task_tx = tx.clone();
    let scanner = Arc::clone(scan);
    let task = tokio::spawn(async move {
        let result = tokio::task::spawn_blocking(move || scanner(&scan_dir))
            .await
            .map_err(|error| error.to_string());
        let _ = task_tx
            .send(ScanReply {
                generation: id,
                dir,
                purpose,
                result,
            })
            .await;
    });
    tasks.insert(id, task);
}

/// Confirm a committed directory and schedule its Me-profile refresh. With no valid
/// directory there is no blocking work; remove the old profile through the same
/// transactional handoff instead.
fn refresh_character_directory(
    app: &mut App,
    agent: &mut Arc<dyn Agent>,
    generation: &mut u64,
    tasks: &mut HashMap<u64, JoinHandle<()>>,
    tx: &mpsc::Sender<ScanReply>,
    scan: &ScanRunner,
) {
    confirm_characters_dir(app);
    if let Some(dir) = app.characters_dir().map(PathBuf::from) {
        request_scan(dir, ScanPurpose::Profile, generation, tasks, tx, scan);
    } else {
        refresh_profile(app, agent, None);
    }
}

/// Remove a completed task and apply its result only if it belongs to the newest
/// request. The boolean tells the loop whether a test observer should be notified.
fn apply_scan_if_current(
    app: &mut App,
    agent: &mut Arc<dyn Agent>,
    reply: ScanReply,
    current_generation: u64,
    tasks: &mut HashMap<u64, JoinHandle<()>>,
) -> bool {
    tasks.remove(&reply.generation);
    if reply.generation != current_generation {
        return false;
    }
    apply_scan_result(app, agent, reply);
    true
}

/// Apply a current scan result. The picker is opened even when the profile rebuild
/// fails; the candidate handoff itself has already preserved the old agent pair.
fn apply_scan_result(app: &mut App, agent: &mut Arc<dyn Agent>, reply: ScanReply) {
    let ScanReply {
        dir,
        purpose,
        result,
        ..
    } = reply;
    match result {
        Err(error) => app.push_message(
            Role::System,
            lang::fill(app.texts().char_scan_failed, &[&error]),
        ),
        Ok(scan) => {
            report_card_scan(app, &dir, &scan);
            refresh_profile(app, agent, scan.self_card);
            if purpose == ScanPurpose::Picker {
                app.open_characters(scan.characters);
            }
        }
    }
}

/// Read the character directory once for the user's own card, off the reply's thread.
/// Startup may finish this before the terminal loop begins. Interactive scans use
/// [`request_scan`] instead; the F3 screen scans again when it opens, so a card added
/// mid-run still shows up there. Nothing is reported here: a directory that cannot be
/// listed simply leaves the app without a profile, and the F3 screen names whatever it
/// could not read when it runs its own scan.
async fn load_self_card(app: &mut App) {
    let Some(dir) = app.characters_dir().map(PathBuf::from) else {
        app.set_self_card(None);
        return;
    };
    let scanned = tokio::task::spawn_blocking(move || character::scan_characters(&dir)).await;
    app.set_self_card(scanned.ok().and_then(|scan| scan.self_card));
}

/// Point the F3 picker at the configured character directory, but only when that path
/// is one. A blank row never is; a path that is not a directory takes the key and its
/// footer hint away and says so, so the picker is never offered with nothing behind
/// it. The row keeps its text either way, so the typo stays visible on the next F2 and
/// a corrected row is confirmed by its own commit.
fn confirm_characters_dir(app: &mut App) {
    let raw = app.config().characters_dir.clone();
    let confirmed = if raw.is_empty() {
        None
    } else {
        let path = PathBuf::from(&raw);
        path.is_dir().then_some(path)
    };
    let rejected = confirmed.is_none() && !raw.is_empty();
    app.set_characters_dir(confirmed);
    if rejected {
        app.push_message(
            Role::System,
            lang::fill(app.texts().chars_not_directory, &[&raw]),
        );
    }
}

/// Apply a mouse wheel event to the view that owns the keyboard. Pickers deliberately
/// remain keyboard-only; help and persona scroll their own text, and chat scrolls history.
fn handle_mouse(app: &mut App, mouse: MouseEvent) {
    let direction = match mouse.kind {
        MouseEventKind::ScrollUp => Direction::Up,
        MouseEventKind::ScrollDown => Direction::Down,
        _ => return,
    };
    if app.help_screen().is_some() {
        app.help_scroll_line(direction);
    } else if app.config_screen().is_some() || app.char_screen().is_some() {
        // F2 and F3 are pickers, not scrollable mouse surfaces.
    } else if app.persona_screen().is_some() {
        app.persona_scroll_line(direction);
    } else {
        app.scroll_line(direction);
    }
}

/// Route literal paste to the focused editable field. Help, persona, and picker
/// screens have no text caret, so paste there is intentionally inert.
fn handle_paste(app: &mut App, text: &str) {
    if app.help_screen().is_some() || app.char_screen().is_some() || app.persona_screen().is_some()
    {
        return;
    }
    if app.config_screen().is_some() {
        app.config_paste(text);
    } else {
        app.paste_input(text);
    }
}

/// Apply a key press to the app state: while a popup is open — the help screen, the
/// configuration screen, the character picker, or the persona screen — that screen owns
/// the keys, otherwise the keys drive the chat.
fn handle_key(app: &mut App, key: KeyEvent) -> Option<KeyOutcome> {
    let control = key.modifiers.contains(KeyModifiers::CONTROL);
    // Quitting and cancelling are global: they serve the reply being generated rather than
    // whichever screen is open, so they are checked before a popup takes the keys.
    if control && key.code == KeyCode::Char('c') {
        app.quit();
        return None;
    }
    if control && key.code == KeyCode::Char('x') {
        return Some(KeyOutcome::Cancel);
    }
    if control && key.code == KeyCode::Char('e') {
        return Some(KeyOutcome::Export);
    }
    // Help sits above every screen: F1 opens it from the chat or over a popup, and while it
    // is open it owns the keys. Closing it reveals whatever was behind it, unchanged.
    if app.help_screen().is_some() {
        return help_key(app, key);
    }
    if key.code == KeyCode::F(1) {
        app.open_help();
        return None;
    }
    if app.config_screen().is_some() {
        return config_key(app, key);
    }
    if app.char_screen().is_some() {
        return character_key(app, key);
    }
    if app.persona_screen().is_some() {
        return persona_key(app, key);
    }
    // Ctrl-J is the portable newline. Some enhanced-keyboard terminals report it
    // as Enter+Ctrl; accepting that shape as well keeps the contract terminal-independent.
    if (control && matches!(key.code, KeyCode::Char('j') | KeyCode::Enter))
        || (key.code == KeyCode::Enter && key.modifiers.contains(KeyModifiers::SHIFT))
    {
        app.insert_char('\n');
        return None;
    }
    if control {
        // Control chords are commands, not text; every one the app defines is handled above.
        return None;
    }
    match key.code {
        KeyCode::F(2) => {
            app.open_config();
            None
        }
        // The scan is the loop's, so this stays a function of the app and the key.
        KeyCode::F(3) if app.characters_enabled() => Some(KeyOutcome::OpenCharacters),
        // The card the screen shows is already in play, so no scan and no outcome — and
        // with no card in play there is nothing to show, so no key either.
        KeyCode::F(4) if app.character_in_play() => {
            app.open_persona();
            None
        }
        KeyCode::Esc => {
            app.clear_input();
            None
        }
        KeyCode::Backspace => {
            app.backspace();
            None
        }
        KeyCode::Left => {
            app.move_input_caret(true);
            None
        }
        KeyCode::Right => {
            app.move_input_caret(false);
            None
        }
        KeyCode::Enter => match app.submit() {
            Submit::Send(prompt) => Some(KeyOutcome::Send(prompt)),
            Submit::Quit | Submit::Empty => None,
        },
        // The arrows move the history a line, which is also how a terminal's wheel arrives
        // here; PageUp and PageDown are the coarse steps.
        KeyCode::Up => {
            app.scroll_line(Direction::Up);
            None
        }
        KeyCode::Down => {
            app.scroll_line(Direction::Down);
            None
        }
        KeyCode::PageUp => {
            app.scroll_up();
            None
        }
        KeyCode::PageDown => {
            app.scroll_down();
            None
        }
        KeyCode::Home => {
            app.scroll_top();
            None
        }
        KeyCode::End => {
            app.scroll_bottom();
            None
        }
        KeyCode::Char(c) => {
            app.insert_char(c);
            None
        }
        _ => None,
    }
}

/// Apply a key press to the open help screen: the arrows scroll a line, PageUp and
/// PageDown a page, Home jumps to the first line, and Esc or a second F1 closes it. The
/// screen only reads a static table, so typing and every key that would open or change
/// something stay inert.
fn help_key(app: &mut App, key: KeyEvent) -> Option<KeyOutcome> {
    if key.modifiers.contains(KeyModifiers::CONTROL) {
        return None;
    }
    match key.code {
        KeyCode::Esc | KeyCode::F(1) => {
            app.close_help();
            None
        }
        KeyCode::Down => {
            app.help_scroll_line(Direction::Down);
            None
        }
        KeyCode::Up => {
            app.help_scroll_line(Direction::Up);
            None
        }
        KeyCode::PageDown => {
            app.help_scroll_page(Direction::Down);
            None
        }
        KeyCode::PageUp => {
            app.help_scroll_page(Direction::Up);
            None
        }
        KeyCode::Home => {
            app.help_home();
            None
        }
        _ => None,
    }
}

/// Apply a key press to the open configuration screen: the arrows and Tab walk its
/// rows, the arrows toggle the stream row and cycle the language and portrait ones,
/// Enter commits, and Esc or a second F2 drops the draft.
fn config_key(app: &mut App, key: KeyEvent) -> Option<KeyOutcome> {
    if key.modifiers.contains(KeyModifiers::CONTROL) {
        return None;
    }
    match key.code {
        KeyCode::Enter => match app.close_config(true) {
            Ok(change) => match change.action {
                Applied::Unchanged => None,
                Applied::RenderOnly => Some(KeyOutcome::Settings(change)),
                Applied::Reconfigured => Some(KeyOutcome::Reconfigure(change)),
                Applied::FreshConversation => Some(KeyOutcome::FreshConfig(change)),
            },
            Err(error) => {
                let notice = error.message(app.texts());
                app.push_message(Role::System, notice);
                None
            }
        },
        KeyCode::Esc | KeyCode::F(2) => {
            let _ = app.close_config(false);
            None
        }
        KeyCode::Down | KeyCode::Tab => {
            app.config_move(Direction::Down);
            None
        }
        KeyCode::Up | KeyCode::BackTab => {
            app.config_move(Direction::Up);
            None
        }
        KeyCode::Left => {
            app.config_arrow(true);
            None
        }
        KeyCode::Right => {
            app.config_arrow(false);
            None
        }
        KeyCode::Backspace => {
            app.config_backspace();
            None
        }
        KeyCode::Char(c) => {
            app.config_insert(c);
            None
        }
        _ => None,
    }
}

/// Apply a key press to the open character screen: Tab and the arrows walk its rows,
/// Enter picks — stepping into a card's scenarios whenever it carries any — Left
/// returns from the scenario list to the cards, and Esc or a second F3 closes without
/// touching the persona. Typing and the chat's own keys are inert here.
fn character_key(app: &mut App, key: KeyEvent) -> Option<KeyOutcome> {
    if key.modifiers.contains(KeyModifiers::CONTROL) {
        return None;
    }
    match key.code {
        KeyCode::Enter => match app.prepare_character() {
            CharacterChange::NoChange => None,
            CharacterChange::Fresh(persona) => Some(KeyOutcome::FreshConversation(persona)),
        },
        KeyCode::Esc | KeyCode::F(3) => {
            app.close_characters();
            None
        }
        KeyCode::Down | KeyCode::Tab => {
            app.character_move(Direction::Down);
            None
        }
        KeyCode::Up | KeyCode::BackTab => {
            app.character_move(Direction::Up);
            None
        }
        KeyCode::Left => {
            app.character_back();
            None
        }
        _ => None,
    }
}

/// Apply a key press to the open persona screen: the arrows scroll a line, PageUp and
/// PageDown a page, Home jumps to the first line, and Esc or a second F4 closes it. The
/// screen only shows the character already in play, so it commits nothing and every key
/// that would change the persona stays inert — those belong to the F3 screen.
fn persona_key(app: &mut App, key: KeyEvent) -> Option<KeyOutcome> {
    if key.modifiers.contains(KeyModifiers::CONTROL) {
        return None;
    }
    match key.code {
        KeyCode::Esc | KeyCode::F(4) => {
            app.close_persona();
            None
        }
        KeyCode::Down => {
            app.persona_scroll_line(Direction::Down);
            None
        }
        KeyCode::Up => {
            app.persona_scroll_line(Direction::Up);
            None
        }
        KeyCode::PageDown => {
            app.persona_scroll_page(Direction::Down);
            None
        }
        KeyCode::PageUp => {
            app.persona_scroll_page(Direction::Up);
            None
        }
        KeyCode::Home => {
            app.persona_home();
            None
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::app::CharStep;
    use crate::config::Field;

    use super::*;
    use crate::agent::{SummaryFuture, SummaryOutcome};
    use futures::stream;
    use futures::{future, stream::BoxStream};
    use ratatui::backend::TestBackend;

    fn press(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    fn ctrl(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::CONTROL)
    }

    fn texts(messages: &[Message]) -> Vec<&str> {
        messages
            .iter()
            .map(|message| message.content.as_str())
            .collect()
    }

    fn usage(prompt: usize, completion: usize) -> Usage {
        Usage {
            prompt_tokens: prompt,
            completion_tokens: completion,
            total_tokens: prompt + completion,
            prompt_tokens_details: None,
        }
    }

    fn select_stream_row(app: &mut App) {
        let row = Field::ORDER
            .iter()
            .position(|field| *field == Field::Stream)
            .expect("the stream field is a row");
        for _ in 0..row {
            handle_key(app, press(KeyCode::Down));
        }
    }

    #[test]
    fn session_capture_excludes_system_notices_and_configured_settings() {
        let mut app = App::new();
        app.push_message(Role::User, "hello");
        app.open_config();
        app.config_insert('x');
        let change = app.close_config(true).expect("draft valid");
        app.commit_config(change);
        assert!(
            app.messages
                .iter()
                .any(|message| message.role == Role::System),
            "the config summary is a system notice on screen"
        );
        let captured = capture_session(&app);
        assert_eq!(captured.len(), 1);
        assert!(captured.iter().all(|message| message.role != "system"));
        assert!(
            captured
                .iter()
                .all(|message| !message.content.contains("config:"))
        );
        assert_eq!(captured[0].content, "hello");
    }

    #[test]
    fn session_export_redacts_configured_api_key() {
        let key = "sk-test-secret";
        let mut app = App::new();
        app.set_config(Config {
            api_key: key.to_string(),
            base_url: String::new(),
            ..Config::default()
        });
        app.push_restored(
            Message {
                role: Role::Agent,
                content: format!("answer {key}"),
                parts: vec![
                    Part::Reasoning {
                        text: format!("think {key}"),
                    },
                    Part::ToolCall {
                        id: format!("id-{key}"),
                        name: format!("lookup-{key}"),
                        arguments: format!("{{\"key\":\"{key}\"}}"),
                    },
                ],
            },
            Some(format!("Persona {key}")),
        );

        let captured_messages = capture_session(&app);
        assert_eq!(captured_messages.len(), 1);
        let captured = &captured_messages[0];
        assert!(!captured.content.contains(key));
        assert!(!captured.label.as_deref().unwrap_or_default().contains(key));
        for part in &captured.parts {
            match part {
                Part::Reasoning { text } => assert!(!text.contains(key)),
                Part::ToolCall {
                    id,
                    name,
                    arguments,
                } => {
                    for value in [id, name, arguments] {
                        assert!(!value.contains(key));
                    }
                }
            }
        }
        assert!(
            app.messages[0].content.contains(key),
            "redaction changes only the captured copy"
        );

        let scratch = Scratch::new("redacted-capture");
        let session_path = scratch.0.join("session.json");
        let export_path = scratch.0.join("export.md");
        session::save(session_path.to_string_lossy().as_ref(), &captured_messages)
            .expect("the redacted session writes");
        session::export(
            export_path.to_string_lossy().as_ref(),
            &captured_messages,
            app.texts(),
        )
        .expect("the redacted export writes");
        assert!(
            !std::fs::read_to_string(session_path)
                .expect("the session reads")
                .contains(key)
        );
        assert!(
            !std::fs::read_to_string(export_path)
                .expect("the export reads")
                .contains(key)
        );

        let mut without_key = App::new();
        without_key.push_message(Role::User, "sk-not-configured");
        let captured = capture_session(&without_key);
        assert_eq!(captured[0].content, "sk-not-configured");
    }

    #[test]
    fn export_and_session_collisions_use_the_dedicated_localized_notice() {
        let scratch = Scratch::new("write-collision");
        let export = scratch.0.join("export.md");
        let alias = scratch.0.join("missing/../export.md");
        let mut app = App::new();
        app.set_config(Config {
            language: lang::Lang::EsMx,
            session_file: alias.to_string_lossy().into_owned(),
            export_file: export.to_string_lossy().into_owned(),
            ..Config::default()
        });
        app.push_message(Role::User, "hello");

        export_session(&mut app);
        assert_eq!(
            app.messages.last().map(|message| message.content.as_str()),
            Some(lang::ES_MX.notice_session_export_collision),
            "the export boundary uses the dedicated localized collision notice"
        );
        assert!(!export.exists(), "a colliding export writes nothing");

        let mut state = SessionState::load(&mut app);
        state.save(&mut app);
        assert_eq!(
            app.messages.last().map(|message| message.content.as_str()),
            Some(lang::ES_MX.notice_session_export_collision),
            "the session boundary also refuses the alias locally"
        );
        assert!(!export.exists(), "a colliding session save writes nothing");
        let notices = app.messages.len();
        state.save(&mut app);
        assert_eq!(
            app.messages.len(),
            notices,
            "a repeated collision does not repeat the notice"
        );
    }

    #[test]
    fn ctrl_e_exports_from_every_popup_too() {
        let mut config = App::new();
        config.open_config();
        assert!(matches!(
            handle_key(&mut config, ctrl(KeyCode::Char('e'))),
            Some(KeyOutcome::Export)
        ));

        let mut help = App::new();
        help.open_help();
        assert!(matches!(
            handle_key(&mut help, ctrl(KeyCode::Char('e'))),
            Some(KeyOutcome::Export)
        ));

        let mut picker = App::new();
        picker.open_characters(Vec::new());
        assert!(matches!(
            handle_key(&mut picker, ctrl(KeyCode::Char('e'))),
            Some(KeyOutcome::Export)
        ));
    }

    #[test]
    fn portrait_only_change_is_local_settings_outcome() {
        let mut app = App::new();
        app.open_config();
        let portrait_row = Field::ORDER
            .iter()
            .position(|field| *field == Field::Portrait)
            .expect("portrait row");
        for _ in 0..portrait_row {
            handle_key(&mut app, press(KeyCode::Down));
        }
        handle_key(&mut app, press(KeyCode::Right));
        assert!(matches!(
            handle_key(&mut app, press(KeyCode::Enter)),
            Some(KeyOutcome::Settings(change)) if change.action == Applied::RenderOnly
        ));
    }

    #[test]
    fn ctrl_c_quits_from_the_chat_and_from_the_screen() {
        let mut app = App::new();
        assert!(handle_key(&mut app, ctrl(KeyCode::Char('c'))).is_none());
        assert!(app.quit);

        let mut app = App::new();
        app.open_config();
        assert!(handle_key(&mut app, ctrl(KeyCode::Char('c'))).is_none());
        assert!(app.quit, "quitting works even with the screen open");
    }

    #[test]
    fn a_plain_c_is_typed_not_a_quit() {
        let mut app = App::new();
        assert!(handle_key(&mut app, press(KeyCode::Char('c'))).is_none());
        assert_eq!(app.input, "c");
        assert!(!app.quit);
    }

    #[cfg(unix)]
    #[test]
    fn terminal_restore_writes_modes_in_reverse_order() {
        let mut output = Vec::new();
        restore_terminal_modes(
            &mut output,
            TERMINAL_KEYBOARD | TERMINAL_BRACKETED_PASTE | TERMINAL_MOUSE | TERMINAL_ALTERNATE,
        );
        assert_eq!(
            String::from_utf8(output).expect("terminal cleanup writes UTF-8 ANSI"),
            "\x1b[<1u\x1b[?2004l\x1b[?1006l\x1b[?1015l\x1b[?1003l\x1b[?1002l\x1b[?1000l\x1b[?1049l",
            "keyboard, paste, mouse, then alternate screen must be restored in reverse setup order"
        );

        let mut output = Vec::new();
        restore_terminal_modes(&mut output, 0);
        assert!(output.is_empty(), "an empty mode mask writes nothing");
    }

    #[cfg(unix)]
    #[test]
    fn terminal_setup_does_not_enable_mouse_capture() {
        let modes = AtomicU8::new(0);
        let mut output = Vec::new();
        write_terminal_setup(&mut output, &modes).expect("terminal setup writes to a buffer");

        let setup = String::from_utf8(output).expect("terminal setup writes UTF-8 ANSI");
        for sequence in [
            "\x1b[?1000h",
            "\x1b[?1002h",
            "\x1b[?1003h",
            "\x1b[?1006h",
            "\x1b[?1015h",
        ] {
            assert!(
                !setup.contains(sequence),
                "mouse capture must stay disabled: {sequence:?}"
            );
        }
        assert_ne!(
            modes.load(AtomicOrdering::Acquire) & TERMINAL_MOUSE,
            0,
            "cleanup still disables a pre-existing mouse mode"
        );
    }

    #[test]
    fn composer_newline_and_caret_keys() {
        let mut app = App::new();
        for c in "ac".chars() {
            handle_key(&mut app, press(KeyCode::Char(c)));
        }
        handle_key(&mut app, press(KeyCode::Left));
        handle_key(&mut app, press(KeyCode::Char('b')));
        assert_eq!(app.input, "abc");
        handle_key(&mut app, press(KeyCode::Backspace));
        assert_eq!(app.input, "ac");

        handle_key(&mut app, KeyEvent::new(KeyCode::Enter, KeyModifiers::SHIFT));
        assert_eq!(app.input, "a\nc");
        handle_key(&mut app, ctrl(KeyCode::Char('j')));
        assert_eq!(app.input, "a\n\nc");
        // Enhanced terminals may report Ctrl-J as Enter+Ctrl.
        handle_key(&mut app, ctrl(KeyCode::Enter));
        assert_eq!(app.input, "a\n\n\nc");
        assert!(!app.quit);
    }

    #[test]
    fn esc_clears_the_input_without_quitting() {
        let mut app = App::new();
        app.input.push_str("draft");

        assert!(handle_key(&mut app, press(KeyCode::Esc)).is_none());
        assert_eq!(app.input, "");
        assert!(!app.quit);
    }

    #[test]
    fn enter_hands_the_turn_back_for_dispatch_exactly_once() {
        let mut app = App::new();
        handle_key(&mut app, press(KeyCode::Char('h')));
        handle_key(&mut app, press(KeyCode::Char('i')));

        assert!(matches!(
            handle_key(&mut app, press(KeyCode::Enter)),
            Some(KeyOutcome::Send(_))
        ));
        assert!(
            app.messages.is_empty(),
            "the turn is recorded when the loop dispatches it, not by the key"
        );
        assert!(
            app.queued_turns().next().is_none(),
            "nor is it queued until the loop's Send arm runs"
        );

        assert!(
            handle_key(&mut app, press(KeyCode::Enter)).is_none(),
            "an empty line does not resend"
        );
        assert_eq!(app.partials().len(), 0);
    }

    #[test]
    fn ctrl_x_asks_to_cancel_and_other_control_chords_are_not_text() {
        let mut app = App::new();
        assert!(matches!(
            handle_key(&mut app, ctrl(KeyCode::Char('x'))),
            Some(KeyOutcome::Cancel)
        ));
        assert_eq!(app.input, "");

        assert!(handle_key(&mut app, ctrl(KeyCode::Char('a'))).is_none());
        assert_eq!(app.input, "", "a control chord is a command, not input");
    }

    #[test]
    fn history_rows_loses_the_chrome_and_never_goes_negative() {
        assert_eq!(history_rows(30), 30 - CHROME_ROWS);
        assert_eq!(history_rows(CHROME_ROWS), 0);
        assert_eq!(
            history_rows(CHROME_ROWS - 1),
            0,
            "a terminal shorter than the chrome still has a viewport"
        );
    }

    #[test]
    fn a_control_chord_does_not_edit_a_screen_field() {
        let mut app = App::new();
        let before = app.config().base_url.clone();
        app.open_config();

        assert!(matches!(
            handle_key(&mut app, ctrl(KeyCode::Char('x'))),
            Some(KeyOutcome::Cancel)
        ));
        assert_eq!(
            app.config_screen().expect("screen open").draft().base_url,
            before,
            "cancel is a command, not a character typed into the row"
        );
    }

    #[test]
    fn ctrl_x_cancels_from_an_open_screen_too() {
        let mut config = App::new();
        config.open_config();
        assert!(matches!(
            handle_key(&mut config, ctrl(KeyCode::Char('x'))),
            Some(KeyOutcome::Cancel)
        ));
        assert!(config.config_screen().is_some(), "the screen stays open");

        let mut characters = App::new();
        characters.open_characters(Vec::new());
        assert!(matches!(
            handle_key(&mut characters, ctrl(KeyCode::Char('x'))),
            Some(KeyOutcome::Cancel)
        ));

        let mut persona = App::new();
        persona.open_persona();
        assert!(matches!(
            handle_key(&mut persona, ctrl(KeyCode::Char('x'))),
            Some(KeyOutcome::Cancel)
        ));
    }

    #[test]
    fn enter_on_quit_exits_without_sending() {
        let mut app = App::new();
        for c in "quit".chars() {
            handle_key(&mut app, press(KeyCode::Char(c)));
        }

        assert!(handle_key(&mut app, press(KeyCode::Enter)).is_none());
        assert!(app.quit);
        assert!(app.messages.is_empty());
    }

    #[test]
    fn paging_keys_move_the_scrollback() {
        let mut app = App::new();
        app.set_viewport_height(21);

        handle_key(&mut app, press(KeyCode::PageUp));
        assert_eq!(app.scrollback(), 10);
        handle_key(&mut app, press(KeyCode::PageDown));
        assert_eq!(app.scrollback(), 0);
        handle_key(&mut app, press(KeyCode::Home));
        assert_eq!(app.scrollback(), usize::MAX);
        handle_key(&mut app, press(KeyCode::End));
        assert_eq!(app.scrollback(), 0);
    }

    #[tokio::test]
    async fn mouse_wheel_scrolls_history() {
        let mut terminal =
            Terminal::new(TestBackend::new(100, 30)).expect("a test terminal builds");
        let mut app = App::new();
        for turn in 0..30 {
            app.push_message(Role::User, format!("message {turn}"));
        }
        app.set_viewport_height(5);
        let wheel = |kind| {
            Event::Mouse(MouseEvent {
                kind,
                column: 10,
                row: 10,
                modifiers: KeyModifiers::NONE,
            })
        };
        let events = vec![
            Ok(wheel(MouseEventKind::ScrollUp)),
            Ok(wheel(MouseEventKind::ScrollUp)),
            Ok(wheel(MouseEventKind::ScrollDown)),
            Ok(Event::Key(ctrl(KeyCode::Char('c')))),
        ];
        event_loop(&mut terminal, &mut app, echo_agent(), stream::iter(events))
            .await
            .expect("the loop runs to completion");
        assert_eq!(app.scrollback(), 1, "two up and one down wheel events");

        let mut help = App::new();
        help.open_help();
        handle_mouse(
            &mut help,
            MouseEvent {
                kind: MouseEventKind::ScrollDown,
                column: 0,
                row: 0,
                modifiers: KeyModifiers::NONE,
            },
        );
        assert_eq!(help.help_screen().expect("help is open").offset(), 1);

        let mut persona = App::new();
        persona.open_persona();
        handle_mouse(
            &mut persona,
            MouseEvent {
                kind: MouseEventKind::ScrollDown,
                column: 0,
                row: 0,
                modifiers: KeyModifiers::NONE,
            },
        );
        assert_eq!(
            persona.persona_screen().expect("persona is open").offset(),
            1
        );

        let mut picker = App::new();
        picker.open_config();
        handle_mouse(
            &mut picker,
            MouseEvent {
                kind: MouseEventKind::ScrollUp,
                column: 0,
                row: 0,
                modifiers: KeyModifiers::NONE,
            },
        );
        assert_eq!(picker.scrollback(), 0, "F2 stays keyboard-only");
    }

    #[test]
    fn the_arrows_scroll_the_history_a_line_each() {
        let mut app = App::new();
        app.set_viewport_height(21);

        handle_key(&mut app, press(KeyCode::Up));
        assert_eq!(app.scrollback(), 1);
        handle_key(&mut app, press(KeyCode::Up));
        assert_eq!(app.scrollback(), 2);
        handle_key(&mut app, press(KeyCode::Down));
        assert_eq!(app.scrollback(), 1);
        handle_key(&mut app, press(KeyCode::Down));
        assert_eq!(app.scrollback(), 0, "the bottom stops it");
        handle_key(&mut app, press(KeyCode::Home));
        handle_key(&mut app, press(KeyCode::Up));
        assert_eq!(
            app.scrollback(),
            usize::MAX,
            "and the top sentinel saturates"
        );
    }

    #[test]
    fn f2_opens_the_screen_and_a_second_f2_drops_it() {
        let mut app = App::new();

        assert!(handle_key(&mut app, press(KeyCode::F(2))).is_none());
        assert!(app.config_screen().is_some());
        assert!(handle_key(&mut app, press(KeyCode::F(2))).is_none());
        assert!(app.config_screen().is_none());
    }

    #[test]
    fn applying_an_edited_screen_asks_for_a_reconfigure() {
        let mut app = App::new();
        app.open_config();
        handle_key(&mut app, press(KeyCode::Char('x')));

        match handle_key(&mut app, press(KeyCode::Enter)) {
            Some(KeyOutcome::Reconfigure(change)) => {
                assert!(change.config.base_url.ends_with('x'));
            }
            _ => panic!("applying an edit must rebuild the backend"),
        }
        assert!(app.config_screen().is_none());
        assert!(
            !app.config().base_url.ends_with('x'),
            "the draft is not live until the candidate agent is built"
        );
    }

    #[test]
    fn invalid_config_commit_keeps_live_state_and_the_offending_row() {
        let mut app = App::new();
        app.open_config();
        let context_row = Field::ORDER
            .iter()
            .position(|field| *field == Field::ContextLimit)
            .expect("the context field is a row");
        for _ in 0..context_row {
            handle_key(&mut app, press(KeyCode::Down));
        }
        handle_key(&mut app, press(KeyCode::Backspace));
        for c in "abc".chars() {
            handle_key(&mut app, press(KeyCode::Char(c)));
        }
        // Move away from the invalid row before pressing Enter: rejection must put the
        // caret back on the offending row rather than leaving it where the user stopped.
        handle_key(&mut app, press(KeyCode::Down));

        let before = app.config().clone();
        let before_epoch = app.backend_epoch();
        assert!(handle_key(&mut app, press(KeyCode::Enter)).is_none());
        assert_eq!(app.config(), &before, "the live config is untouched");
        assert_eq!(app.backend_epoch(), before_epoch, "no backend is rebuilt");
        let screen = app
            .config_screen()
            .expect("a rejected draft keeps the screen open");
        assert_eq!(screen.selected(), context_row);
        assert_eq!(screen.value(context_row), "abc");
        assert!(
            screen.error().is_some(),
            "the screen carries the rejection for the popup to show"
        );
        let notice = app
            .messages
            .last()
            .expect("the rejection is visible")
            .content
            .as_str();
        assert!(notice.contains("invalid") && notice.contains("abc"));

        assert!(handle_key(&mut app, press(KeyCode::Esc)).is_none());
        assert!(app.config_screen().is_none(), "Esc still cancels the draft");
        assert_eq!(app.config(), &before);
        assert_eq!(app.backend_epoch(), before_epoch);
    }

    #[test]
    fn applying_an_untouched_screen_does_not_reconfigure() {
        let mut app = App::new();
        app.open_config();

        assert!(handle_key(&mut app, press(KeyCode::Enter)).is_none());
        assert!(app.config_screen().is_none());
        assert!(app.messages.is_empty());
    }

    #[test]
    fn esc_cancels_the_screen_and_keeps_the_settings() {
        let mut app = App::new();
        app.open_config();
        handle_key(&mut app, press(KeyCode::Char('x')));

        assert!(handle_key(&mut app, press(KeyCode::Esc)).is_none());
        assert!(app.config_screen().is_none());
        assert_eq!(app.config(), &Config::default());
        assert!(app.input.is_empty());
    }

    #[test]
    fn screen_keys_edit_the_draft_not_the_chat_input() {
        let mut app = App::new();
        app.open_config();

        handle_key(&mut app, press(KeyCode::Char('x')));
        handle_key(&mut app, press(KeyCode::Backspace));
        handle_key(&mut app, press(KeyCode::Down));

        assert_eq!(app.input, "");
        assert_eq!(app.config_screen().expect("screen open").selected(), 1);
    }

    #[test]
    fn left_and_right_toggle_only_the_stream_row() {
        let mut app = App::new();
        app.open_config();
        handle_key(&mut app, press(KeyCode::Left));
        assert!(
            app.config_screen().expect("screen open").draft().stream,
            "row 0 is the base URL, not the toggle"
        );

        select_stream_row(&mut app);
        handle_key(&mut app, press(KeyCode::Left));
        assert!(!app.config_screen().expect("screen open").draft().stream);
        handle_key(&mut app, press(KeyCode::Right));
        assert!(app.config_screen().expect("screen open").draft().stream);
    }

    #[test]
    fn tab_and_backtab_walk_the_screen_rows() {
        let mut app = App::new();
        app.open_config();

        handle_key(&mut app, press(KeyCode::Tab));
        assert_eq!(app.config_screen().expect("screen open").selected(), 1);
        handle_key(&mut app, press(KeyCode::BackTab));
        assert_eq!(app.config_screen().expect("screen open").selected(), 0);
    }

    /// A scanned card, as the picker holds it after the loop's scan.
    fn card(name: &str, scenarios: &[&str]) -> character::Character {
        character::Character {
            name: name.to_string(),
            path: PathBuf::from(format!("{name}.json")),
            scenarios: scenarios
                .iter()
                .map(|scenario| (*scenario).to_string())
                .collect(),
            description: "A dryad of the Eldoria glade.".to_string(),
            personality: String::new(),
            system_notes: String::new(),
            post_history: String::new(),
            first_mes: String::new(),
            greetings: Vec::new(),
            art: None,
        }
    }

    /// The card directory the F3 key is offered from; `handle_key` never reads it, so
    /// the path itself is never opened.
    fn enable_characters(app: &mut App) {
        app.set_characters_dir(Some(PathBuf::from("characters")));
    }

    /// Put a card in play through the picker's own keys, which is what puts the persona
    /// screen's one dependency in place.
    fn play_character(app: &mut App) {
        enable_characters(app);
        app.open_characters(vec![card("Solo", &[])]);
        handle_key(app, press(KeyCode::Down));
        let Some(KeyOutcome::FreshConversation(persona)) = handle_key(app, press(KeyCode::Enter))
        else {
            panic!("committing the card asks for a fresh conversation");
        };
        app.commit_character(persona.map(|persona| *persona));
        app.prompt_changed();
        assert!(app.character_in_play(), "the card is in play");
    }

    #[test]
    fn f3_asks_to_open_the_character_screen_and_a_second_f3_closes_it() {
        let mut app = App::new();
        enable_characters(&mut app);

        assert!(
            matches!(
                handle_key(&mut app, press(KeyCode::F(3))),
                Some(KeyOutcome::OpenCharacters)
            ),
            "the scan is the loop's, so the key only asks"
        );
        app.open_characters(vec![card("Solo", &[])]);
        assert!(app.char_screen().is_some());

        assert!(handle_key(&mut app, press(KeyCode::F(3))).is_none());
        assert!(app.char_screen().is_none());
        assert!(app.persona().is_none(), "closing changes nothing");
        assert!(app.messages.is_empty(), "nor says anything");
    }

    #[test]
    fn f3_is_a_no_op_when_the_character_feature_is_off() {
        let mut app = App::new();

        assert!(handle_key(&mut app, press(KeyCode::F(3))).is_none());
        assert!(app.char_screen().is_none());
        assert_eq!(app.input, "", "and F3 is not typed into the input");
    }

    #[test]
    fn f1_opens_the_help_screen_and_a_second_f1_closes_it() {
        let mut app = App::new();

        assert!(handle_key(&mut app, press(KeyCode::F(1))).is_none());
        assert!(app.help_screen().is_some());
        assert_eq!(app.help_screen().map(|screen| screen.offset()), Some(0));

        assert!(handle_key(&mut app, press(KeyCode::F(1))).is_none());
        assert!(app.help_screen().is_none());
        assert_eq!(app.input, "", "and F1 is not typed into the input");
    }

    #[test]
    fn the_help_screen_takes_the_scrolling_keys_and_no_other() {
        let mut app = App::new();
        app.set_viewport_height(20);
        handle_key(&mut app, press(KeyCode::F(1)));

        handle_key(&mut app, press(KeyCode::Down));
        assert_eq!(app.help_screen().map(|screen| screen.offset()), Some(1));
        handle_key(&mut app, press(KeyCode::PageDown));
        assert_eq!(
            app.help_screen().map(|screen| screen.offset()),
            Some(11),
            "a page is half the viewport, as on the persona screen",
        );
        handle_key(&mut app, press(KeyCode::Home));
        assert_eq!(app.help_screen().map(|screen| screen.offset()), Some(0));
        handle_key(&mut app, press(KeyCode::Up));
        assert_eq!(
            app.help_screen().map(|screen| screen.offset()),
            Some(0),
            "the first line stops the view",
        );

        handle_key(&mut app, press(KeyCode::Char('h')));
        handle_key(&mut app, press(KeyCode::Enter));
        assert_eq!(
            app.input, "",
            "typing is inert on a screen that edits nothing"
        );
        assert!(app.partials().is_empty(), "and Enter sends nothing");

        handle_key(&mut app, press(KeyCode::F(2)));
        handle_key(&mut app, press(KeyCode::F(3)));
        handle_key(&mut app, press(KeyCode::F(4)));
        assert!(
            app.help_screen().is_some(),
            "no other key takes the screen away"
        );
        assert!(app.config_screen().is_none());
        assert!(app.char_screen().is_none());
        assert!(app.persona_screen().is_none());

        handle_key(&mut app, press(KeyCode::Esc));
        assert!(app.help_screen().is_none(), "Esc closes it");
    }

    #[test]
    fn f1_opens_help_over_a_popup_and_closing_it_returns_to_it() {
        let mut app = App::new();
        handle_key(&mut app, press(KeyCode::F(2)));
        assert!(app.config_screen().is_some());

        handle_key(&mut app, press(KeyCode::F(1)));
        assert!(app.help_screen().is_some());
        assert!(
            app.config_screen().is_some(),
            "the screen behind help is untouched"
        );

        handle_key(&mut app, press(KeyCode::Esc));
        assert!(app.help_screen().is_none());
        assert!(
            app.config_screen().is_some(),
            "Esc closed help, not the screen under it"
        );
        handle_key(&mut app, press(KeyCode::Esc));
        assert!(app.config_screen().is_none());
    }

    #[test]
    fn f4_opens_the_persona_screen_and_a_second_f4_closes_it() {
        let mut app = App::new();
        app.set_viewport_height(20);
        play_character(&mut app);
        let notices = app.messages.len();

        assert!(handle_key(&mut app, press(KeyCode::F(4))).is_none());
        assert!(
            app.persona_screen().is_some(),
            "the card is already in the app, so the key needs no outcome",
        );

        assert!(handle_key(&mut app, press(KeyCode::F(4))).is_none());
        assert!(app.persona_screen().is_none());
        assert_eq!(
            app.messages.len(),
            notices,
            "opening or closing says nothing beyond the choice that put the card in play",
        );
    }

    #[test]
    fn f4_is_a_no_op_until_a_character_is_in_play() {
        let mut app = App::new();
        enable_characters(&mut app);
        assert!(
            !app.character_in_play(),
            "a directory to pick from is not a character"
        );

        assert!(handle_key(&mut app, press(KeyCode::F(4))).is_none());
        assert!(
            app.persona_screen().is_none(),
            "nothing to show, so no screen"
        );
        assert_eq!(app.input, "", "and F4 is not typed into the input");
    }

    #[test]
    fn the_persona_screen_takes_the_scrolling_keys_and_no_other() {
        let mut app = App::new();
        app.set_viewport_height(20);
        play_character(&mut app);
        handle_key(&mut app, press(KeyCode::F(4)));

        handle_key(&mut app, press(KeyCode::Down));
        assert_eq!(app.persona_screen().map(|screen| screen.offset()), Some(1));
        handle_key(&mut app, press(KeyCode::PageDown));
        assert_eq!(
            app.persona_screen().map(|screen| screen.offset()),
            Some(11),
            "PageDown moves a page, not a line",
        );
        handle_key(&mut app, press(KeyCode::Home));
        assert_eq!(app.persona_screen().map(|screen| screen.offset()), Some(0));
        handle_key(&mut app, press(KeyCode::PageUp));
        assert_eq!(
            app.persona_screen().map(|screen| screen.offset()),
            Some(0),
            "and the first line stops it",
        );

        handle_key(&mut app, press(KeyCode::Char('h')));
        handle_key(&mut app, press(KeyCode::Enter));
        assert_eq!(
            app.input, "",
            "typing is inert on a screen that edits nothing"
        );
        assert!(app.partials().is_empty(), "and Enter sends nothing");

        handle_key(&mut app, press(KeyCode::F(2)));
        handle_key(&mut app, press(KeyCode::F(3)));
        assert!(
            app.persona_screen().is_some(),
            "F2 and F3 belong to no other screen while it is open"
        );
        assert!(app.config_screen().is_none());
        assert!(app.char_screen().is_none());

        handle_key(&mut app, press(KeyCode::Esc));
        assert!(app.persona_screen().is_none(), "Esc closes it");
        assert_eq!(app.input, "", "and does not clear the input behind it");
    }

    #[test]
    fn enter_on_the_character_screen_reconfigures_and_names_the_character() {
        let mut app = App::new();
        enable_characters(&mut app);
        handle_key(&mut app, press(KeyCode::F(3)));
        app.open_characters(vec![card("Aurelia", &["Beasts in the glade."])]);
        handle_key(&mut app, press(KeyCode::Down));
        assert!(
            handle_key(&mut app, press(KeyCode::Enter)).is_none(),
            "a card carrying one scenario steps to its scenario list first",
        );
        assert_eq!(
            app.char_screen().expect("still open").step(),
            CharStep::Scenario,
        );
        handle_key(&mut app, press(KeyCode::Down));

        let Some(KeyOutcome::FreshConversation(persona)) =
            handle_key(&mut app, press(KeyCode::Enter))
        else {
            panic!("committing the card asks for a fresh conversation");
        };
        assert!(app.char_screen().is_none());
        assert!(
            app.persona().is_none(),
            "the candidate is not installed before the backend is built"
        );
        app.commit_character(persona.map(|persona| *persona));
        app.prompt_changed();

        let notice = app.messages.last().expect("a notice");
        assert_eq!(notice.role, Role::System);
        assert!(notice.content.contains("Aurelia"), "{}", notice.content);
        assert!(
            notice.content.contains("Beasts in the glade."),
            "the scenario the picker's row named is in play, and the notice says so: {}",
            notice.content,
        );
        let history: String = texts(&app.messages).concat();
        assert!(
            !history.contains("You are Aurelia"),
            "the composed persona stays out of the history: {history}"
        );
        assert!(
            app.persona()
                .expect("a persona")
                .contains("You are Aurelia.")
        );
    }

    #[test]
    fn character_screen_keys_stay_out_of_the_chat() {
        let mut app = App::new();
        app.open_characters(vec![card("Solo", &[])]);

        handle_key(&mut app, press(KeyCode::Char('h')));
        handle_key(&mut app, press(KeyCode::Backspace));
        handle_key(&mut app, press(KeyCode::PageUp));
        assert_eq!(app.input, "", "typing is inert while the picker is open");
        assert_eq!(app.scrollback(), 0, "so is paging");
        assert_eq!(app.char_screen().expect("still open").selected(), 0);
    }

    #[test]
    fn left_returns_the_character_screen_to_the_card_list() {
        let mut app = App::new();
        app.open_characters(vec![card("Aurelia", &["One.", "Two."])]);
        handle_key(&mut app, press(KeyCode::Down));
        handle_key(&mut app, press(KeyCode::Enter));
        assert_eq!(
            app.char_screen().expect("still open").step(),
            CharStep::Scenario,
            "two scenarios step into the scenario list"
        );

        handle_key(&mut app, press(KeyCode::Left));
        assert_eq!(
            app.char_screen().expect("still open").step(),
            CharStep::Characters
        );
    }

    #[test]
    fn finish_notices_are_localized_and_epoch_scoped() {
        let mut app = App::new();
        let epoch = app.backend_epoch();
        let text = finish_notice(app.texts(), &FinishReason::Length).expect("a length notice");
        apply_reply(&mut app, AgentReply::Notice { text, epoch });
        assert_eq!(app.messages.len(), 1);
        assert_eq!(app.messages[0].role, Role::System);
        assert!(app.messages[0].content.contains("token limit"));

        let stale = finish_notice(app.texts(), &FinishReason::ContentFilter)
            .expect("a content-filter notice");
        apply_reply(
            &mut app,
            AgentReply::Notice {
                text: stale,
                epoch: epoch + 1,
            },
        );
        assert_eq!(app.messages.len(), 1, "a stale notice is ignored");

        let mut spanish = App::new();
        spanish.set_config(Config {
            language: lang::Lang::EsMx,
            ..Config::default()
        });
        let epoch = spanish.backend_epoch();
        let text = finish_notice(spanish.texts(), &FinishReason::ContentFilter)
            .expect("a Spanish content-filter notice");
        apply_reply(&mut spanish, AgentReply::Notice { text, epoch });
        assert!(spanish.messages[0].content.contains("filtro de contenido"));
    }

    #[test]
    fn a_finished_reply_records_usage_and_becomes_an_agent_turn() {
        let mut app = App::new();
        app.begin(RequestId(0), "prompt".to_string());
        app.append_delta(RequestId(0), "hello");

        apply_reply(
            &mut app,
            AgentReply::Finished {
                id: RequestId(0),
                result: Ok("hello".to_string()),
                parts: Vec::new(),
                usage: Some(usage(10, 2)),
                epoch: 0,
            },
        );

        assert_eq!(app.partials().len(), 0);
        assert_eq!(
            app.messages.last().map(|message| message.content.as_str()),
            Some("hello")
        );
        assert_eq!(
            app.budget_tokens(),
            (15, false),
            "the endpoint's prompt, plus the reply that landed after it was measured"
        );
    }

    #[test]
    fn a_reply_over_the_budget_is_flagged() {
        let mut app = App::new();
        app.set_config(Config {
            context_limit: NonZeroUsize::new(100),
            ..Config::default()
        });
        app.begin(RequestId(0), "prompt".to_string());

        apply_reply(
            &mut app,
            AgentReply::Finished {
                id: RequestId(0),
                result: Ok("done".to_string()),
                parts: Vec::new(),
                usage: Some(usage(150, 5)),
                epoch: 0,
            },
        );

        let notice = app.messages.last().expect("a notice");
        assert_eq!(notice.role, Role::System);
        assert!(notice.content.contains("155"));
        assert!(notice.content.contains("100"));
    }

    #[test]
    fn a_reply_within_the_budget_is_not_flagged() {
        let mut app = App::new();
        app.set_config(Config {
            context_limit: NonZeroUsize::new(100),
            ..Config::default()
        });
        app.begin(RequestId(0), "prompt".to_string());

        apply_reply(
            &mut app,
            AgentReply::Finished {
                id: RequestId(0),
                result: Ok("done".to_string()),
                parts: Vec::new(),
                usage: Some(usage(90, 5)),
                epoch: 0,
            },
        );

        assert_eq!(
            app.messages.last().map(|message| message.role),
            Some(Role::Agent)
        );
    }

    #[test]
    fn a_reply_without_a_budget_is_never_flagged() {
        let mut app = App::new();
        app.begin(RequestId(0), "prompt".to_string());

        apply_reply(
            &mut app,
            AgentReply::Finished {
                id: RequestId(0),
                result: Ok("done".to_string()),
                parts: Vec::new(),
                usage: Some(usage(1_000_000, 5)),
                epoch: 0,
            },
        );

        assert_eq!(
            app.messages.last().map(|message| message.role),
            Some(Role::Agent)
        );
    }

    #[test]
    fn a_failed_reply_surfaces_the_error() {
        let mut app = App::new();
        app.begin(RequestId(0), "prompt".to_string());

        apply_reply(
            &mut app,
            AgentReply::Finished {
                id: RequestId(0),
                result: Err(AgentError::Response("boom".to_string())),
                parts: Vec::new(),
                usage: None,
                epoch: 0,
            },
        );

        let notice = app.messages.last().expect("a notice");
        assert_eq!(notice.role, Role::System);
        assert!(notice.content.contains("boom"));
        assert_eq!(app.partials().len(), 0);
    }

    #[test]
    fn a_delta_reaches_the_partial_for_its_id() {
        let mut app = App::new();
        app.begin(RequestId(3), "prompt".to_string());

        apply_reply(
            &mut app,
            AgentReply::Delta {
                id: RequestId(3),
                text: "tok".to_string(),
                epoch: 0,
            },
        );

        assert_eq!(app.partials()[0].text, "tok");
    }

    #[test]
    fn a_recap_applies_only_to_the_generation_it_was_built_from() {
        let mut app = App::new();
        for turn in 0..4 {
            app.push_message(Role::User, format!("q{turn}"));
            app.push_message(Role::Agent, format!("a{turn}"));
        }
        let generation = app.compactions();

        let committed = apply_reply(
            &mut app,
            AgentReply::Compacted {
                summary: "first".to_string(),
                replaced: 6,
                generation,
                epoch: 0,
            },
        );
        assert!(
            committed,
            "a compaction that reshaped history is a save trigger"
        );
        assert_eq!(
            app.messages.first().map(|message| message.content.as_str()),
            Some("first")
        );
        assert_eq!(app.compactions(), RecapGeneration(1));

        let committed = apply_reply(
            &mut app,
            AgentReply::Compacted {
                summary: "stale".to_string(),
                replaced: 6,
                generation,
                epoch: 0,
            },
        );
        assert!(
            !committed,
            "a stale compaction changes nothing and does not save"
        );
        assert_eq!(
            app.messages.first().map(|message| message.content.as_str()),
            Some("first")
        );
        assert_eq!(app.compactions(), RecapGeneration(1));
    }

    #[test]
    fn a_window_probe_from_an_older_backend_is_dropped() {
        let mut app = App::new();
        let stale = app.backend_epoch();
        app.open_config();
        app.config_insert('9');
        let change = app.close_config(true).expect("the test draft is valid");
        assert_eq!(change.action, Applied::Reconfigured);
        app.commit_config(change);
        let current = app.backend_epoch();
        assert_ne!(current, stale, "a committed change names a new backend");

        apply_reply(
            &mut app,
            AgentReply::Window {
                tokens: 4096,
                epoch: stale,
            },
        );
        assert_eq!(
            app.context_window(),
            None,
            "the old endpoint's window prices nothing"
        );

        apply_reply(
            &mut app,
            AgentReply::Window {
                tokens: 4096,
                epoch: current,
            },
        );
        assert_eq!(app.context_window(), Some(4096));
        apply_reply(
            &mut app,
            AgentReply::Window {
                tokens: 0,
                epoch: current,
            },
        );
        assert_eq!(
            app.context_window(),
            None,
            "a zero probe clears the window that endpoint previously reported"
        );
    }

    #[test]
    fn backend_reconfiguration_is_epoch_scoped_and_transactional() {
        // A draft is not live state. Dropping it models a failed candidate build: the
        // old config, epoch, and history all remain exactly as they were.
        let mut transactional = App::new();
        transactional.push_message(Role::User, "keep");
        let before = transactional.config().clone();
        let before_epoch = transactional.backend_epoch();
        let before_messages = transactional.messages.clone();
        transactional.open_config();
        transactional.config_insert('x');
        let change = transactional
            .close_config(true)
            .expect("the test draft is valid");
        assert_eq!(transactional.config(), &before);
        assert_eq!(transactional.backend_epoch(), before_epoch);
        assert_eq!(transactional.messages, before_messages);
        drop(change);
        assert_eq!(transactional.config(), &before);
        assert_eq!(transactional.backend_epoch(), before_epoch);
        assert_eq!(transactional.messages, before_messages);

        let mut app = App::new();
        app.set_config(Config {
            context_limit: NonZeroUsize::new(100),
            ..Config::default()
        });
        app.push_message(Role::User, "question");
        app.begin(RequestId(0), "question".to_string());
        app.append_delta(RequestId(0), "old ");
        app.set_context_window(4096);
        app.record_usage(Some(usage(10, 1)));
        let old_epoch = app.backend_epoch();
        let draft = Config {
            model: "new-model".to_string(),
            ..app.config().clone()
        };
        app.commit_config(ConfigChange {
            action: Applied::Reconfigured,
            config: draft,
        });
        assert_ne!(app.backend_epoch(), old_epoch);
        assert_eq!(app.context_window(), None);
        assert_eq!(app.prompt_anchor(), None);
        assert_eq!(app.last_total_tokens(), None);

        // The old request may finish its visible turn, but none of its measurements or
        // recap can leak into the model generation that replaced it.
        apply_reply(
            &mut app,
            AgentReply::Finished {
                id: RequestId(0),
                result: Ok("old reply".to_string()),
                parts: Vec::new(),
                usage: Some(usage(999, 99)),
                epoch: old_epoch,
            },
        );
        assert_eq!(
            app.messages.last().map(|message| message.content.as_str()),
            Some("old reply")
        );
        assert!(app.partials().is_empty());
        assert_eq!(app.last_total_tokens(), None);
        assert_eq!(app.prompt_anchor(), None);
        assert_eq!(app.session_tps(), None);
        let generation = app.compactions();
        apply_reply(
            &mut app,
            AgentReply::Compacted {
                summary: "stale recap".to_string(),
                replaced: 1,
                generation,
                epoch: old_epoch,
            },
        );
        assert!(
            !app.messages
                .iter()
                .any(|message| message.role == Role::Summary)
        );

        // Prompt-only changes keep the endpoint window and session measurements, while
        // clearing the anchor that described the old prompt.
        let mut prompt = App::new();
        prompt.set_context_window(4096);
        prompt.record_usage(Some(usage(10, 1)));
        let prompt_epoch = prompt.backend_epoch();
        prompt.commit_config(ConfigChange {
            action: Applied::Reconfigured,
            config: Config {
                user_name: "New name".to_string(),
                ..prompt.config().clone()
            },
        });
        assert_ne!(prompt.backend_epoch(), prompt_epoch);
        assert_eq!(prompt.context_window(), Some(4096));
        assert_eq!(prompt.last_total_tokens(), Some(11));
        assert_eq!(prompt.prompt_anchor(), None);

        // Portrait is render-only: no agent rebuild, epoch bump, or measurement reset.
        let mut render = App::new();
        render.set_context_window(4096);
        render.record_usage(Some(usage(10, 1)));
        let render_epoch = render.backend_epoch();
        render.commit_config(ConfigChange {
            action: Applied::RenderOnly,
            config: Config {
                portrait: crate::config::PortraitMode::Blocks,
                ..render.config().clone()
            },
        });
        assert_eq!(render.backend_epoch(), render_epoch);
        assert_eq!(render.context_window(), Some(4096));
        assert!(render.prompt_anchor().is_some());
        assert_eq!(render.last_total_tokens(), Some(11));
    }

    #[test]
    fn f3_self_card_scan_refreshes_agent_profile() {
        let mut old = card("Me", &[]);
        old.description = "the old profile".to_string();
        let mut app = App::new();
        app.set_self_card(Some(old.clone()));
        app.push_message(Role::User, "keep this turn");
        app.set_context_window(4096);
        app.record_usage(Some(usage(10, 1)));
        let old_epoch = app.backend_epoch();
        let old_messages = app.messages.clone();
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let builder_seen = Arc::clone(&seen);
        let mut agent = echo_agent();
        let mut new = card("Me", &[]);
        new.description = "the new profile from F3".to_string();

        refresh_profile_with(&mut app, &mut agent, Some(new), move |_config, parts| {
            builder_seen
                .lock()
                .expect("the capture lock")
                .push(parts.2.clone());
            Ok((echo_agent(), None))
        });

        let captured = seen.lock().expect("the capture lock");
        assert_eq!(captured.len(), 1, "a changed profile builds one candidate");
        assert!(
            captured[0]
                .as_deref()
                .is_some_and(|profile| profile.contains("the new profile from F3")),
            "the candidate receives the scanned Me profile: {captured:?}"
        );
        drop(captured);
        assert_ne!(app.backend_epoch(), old_epoch);
        assert_eq!(app.prompt_anchor(), None);
        assert_eq!(app.context_window(), Some(4096));
        assert_eq!(app.last_total_tokens(), Some(11));
        assert_eq!(app.messages, old_messages);
        assert!(
            app.self_profile()
                .is_some_and(|profile| profile.contains("the new profile from F3"))
        );

        // A failed candidate is not a partial profile refresh: the installed card and
        // epoch stay old, and the existing conversation remains usable.
        let mut failed = App::new();
        failed.set_self_card(Some(old));
        failed.push_message(Role::User, "still here");
        let failed_epoch = failed.backend_epoch();
        let mut failed_agent = echo_agent();
        let mut replacement = card("Me", &[]);
        replacement.description = "cannot be built".to_string();
        refresh_profile_with(
            &mut failed,
            &mut failed_agent,
            Some(replacement),
            |_config, _parts| Err(AgentError::Response("candidate failed".to_string())),
        );
        assert_eq!(failed.backend_epoch(), failed_epoch);
        assert!(
            failed
                .self_profile()
                .is_some_and(|profile| profile.contains("the old profile"))
        );
        assert!(
            failed
                .messages
                .iter()
                .any(|message| message.content == "still here")
        );
    }

    #[test]
    fn a_card_directory_that_came_up_short_says_why() {
        let dir = PathBuf::from("characters");

        let mut app = App::new();
        report_card_scan(
            &mut app,
            &dir,
            &character::CardScan {
                self_card: None,
                characters: Vec::new(),
                skipped: Vec::new(),
                listing_failed: true,
            },
        );
        let notice = app.messages.last().expect("a notice");
        assert_eq!(notice.role, Role::System);
        assert!(
            notice.content.contains("cannot read") && notice.content.contains("characters"),
            "{}",
            notice.content
        );

        let mut app = App::new();
        report_card_scan(
            &mut app,
            &dir,
            &character::CardScan {
                characters: Vec::new(),
                self_card: None,
                skipped: vec!["broken".to_string(), "Aurelia".to_string()],
                listing_failed: false,
            },
        );
        let notice = app.messages.last().expect("a notice");
        assert!(
            notice.content.contains("broken") && notice.content.contains("Aurelia"),
            "the cards that failed to load are named: {}",
            notice.content
        );

        let mut app = App::new();
        report_card_scan(&mut app, &dir, &character::CardScan::default());
        assert!(app.messages.is_empty(), "a clean scan says nothing");
    }

    #[test]
    fn a_configured_directory_that_exists_is_the_one_the_picker_reads() {
        let scratch = Scratch::new("confirm");
        let mut app = App::new();
        app.set_config(Config {
            characters_dir: scratch.0.to_string_lossy().into_owned(),
            ..Config::default()
        });

        confirm_characters_dir(&mut app);

        assert_eq!(app.characters_dir(), Some(scratch.0.as_path()));
        assert!(app.characters_enabled(), "an existing directory offers F3");
        assert!(app.messages.is_empty(), "and nothing is said about it");
    }

    #[test]
    fn a_configured_path_that_is_not_a_directory_takes_the_picker_away() {
        let scratch = Scratch::new("confirm-missing");
        let mut app = App::new();
        let mut config = Config {
            characters_dir: scratch.0.to_string_lossy().into_owned(),
            ..Config::default()
        };
        app.set_config(config.clone());
        confirm_characters_dir(&mut app);
        assert!(app.characters_enabled(), "the picker starts out offered");

        config.characters_dir = "no/such/directory".to_string();
        app.set_config(config.clone());
        confirm_characters_dir(&mut app);

        assert!(
            app.characters_dir().is_none() && !app.characters_enabled(),
            "the key and its footer hint go with the directory"
        );
        let notice = app.messages.last().expect("a notice");
        assert_eq!(notice.role, Role::System);
        assert!(
            notice.content.contains("no/such/directory")
                && notice.content.contains("not a directory"),
            "the rejected path is named, not dropped in silence: {}",
            notice.content
        );
        assert_eq!(
            app.config().characters_dir,
            "no/such/directory",
            "the row keeps its text, so the typo is still there to fix"
        );

        config.characters_dir = String::new();
        app.set_config(config);
        confirm_characters_dir(&mut app);
        assert!(
            app.messages.len() == 1,
            "a cleared row is the off state, not another rejection"
        );
        assert!(!app.characters_enabled());
    }

    #[test]
    fn a_characters_directory_in_the_working_directory_seeds_the_setting() {
        let scratch = Scratch::new("seed-characters");
        std::fs::create_dir(scratch.0.join("characters")).expect("the directory is made");

        let mut config = Config::default();
        seed_characters_dir(&mut config, &scratch.0);

        assert_eq!(config.characters_dir, "characters");
    }

    #[test]
    fn agents_beats_characters_when_the_working_directory_holds_both() {
        let scratch = Scratch::new("seed-agents");
        std::fs::create_dir(scratch.0.join("characters")).expect("the second directory");
        std::fs::create_dir(scratch.0.join("agents")).expect("the first directory");

        let mut config = Config::default();
        seed_characters_dir(&mut config, &scratch.0);

        assert_eq!(
            config.characters_dir, "agents",
            "agents is the name looked for first"
        );
    }

    #[test]
    fn a_directory_the_working_directory_offers_never_overrides_the_configured_one() {
        let scratch = Scratch::new("seed-configured");
        std::fs::create_dir(scratch.0.join("characters")).expect("the directory is made");

        let mut config = Config {
            characters_dir: "/elsewhere/cards".to_string(),
            ..Config::default()
        };
        seed_characters_dir(&mut config, &scratch.0);

        assert_eq!(
            config.characters_dir, "/elsewhere/cards",
            "a named directory is what the run uses, found or not"
        );
    }

    #[test]
    fn a_file_of_the_right_name_is_not_a_card_directory() {
        let scratch = Scratch::new("seed-file");
        std::fs::write(scratch.0.join("characters"), "not a directory")
            .expect("the file is written");

        let mut config = Config::default();
        seed_characters_dir(&mut config, &scratch.0);

        assert!(
            config.characters_dir.is_empty(),
            "nothing is seeded, so the picker stays off rather than pointing at a file"
        );
    }

    fn echo_agent() -> Arc<dyn Agent> {
        agent::build_agent(
            &Config {
                base_url: String::new(),
                ..Config::default()
            },
            None,
            None,
            None,
        )
        .expect("a blank base URL builds the echo placeholder")
        .0
    }

    fn screen(terminal: &Terminal<TestBackend>) -> String {
        terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|cell| cell.symbol())
            .collect()
    }

    /// An agent whose recap reports a bounded retry, so the reply task's notice
    /// forwarding can be observed without a network endpoint.
    struct RecapNoticeAgent;

    impl Agent for RecapNoticeAgent {
        fn send(&self, _history: Vec<Message>) -> BoxStream<'_, Result<AgentChunk, AgentError>> {
            stream::once(async { Ok(AgentChunk::Delta("echo".to_string())) }).boxed()
        }

        fn summarize(
            &self,
            _old: Vec<Message>,
            _reserve: usize,
            _window: Option<usize>,
        ) -> SummaryFuture<'_> {
            Box::pin(future::ready(SummaryOutcome {
                result: Ok(("recap".to_string(), None)),
                retries: vec![crate::agent::RetryOutcome::Retry {
                    delay: std::time::Duration::from_millis(5000),
                }],
            }))
        }
    }

    #[tokio::test]
    async fn a_recap_retry_outcome_is_announced() {
        let mut app = App::new();
        app.set_config(Config {
            context_limit: NonZeroUsize::new(1028),
            base_url: String::new(),
            ..Config::default()
        });
        for turn in 0..4 {
            app.push_message(Role::User, format!("q{turn}"));
            app.push_message(Role::Agent, format!("a{turn}"));
        }
        app.push_message(Role::User, "q4".to_string());
        app.begin(RequestId(0), "q4".to_string());

        let (tx, mut rx) = mpsc::channel(32);
        spawn_reply(&app, Arc::new(RecapNoticeAgent), tx, RequestId(0))
            .await
            .expect("the reply task finishes");

        let mut notices = Vec::new();
        while let Ok(reply) = rx.try_recv() {
            if let AgentReply::Notice { text, .. } = reply {
                notices.push(text);
            }
        }
        let expected = retry_notice(
            &crate::agent::RetryOutcome::Retry {
                delay: std::time::Duration::from_millis(5000),
            },
            lang::texts(lang::Lang::EnUs),
        )
        .expect("a scheduled retry has a notice");
        assert!(
            notices.contains(&expected),
            "the recap retry notice must reach the loop: {notices:?}"
        );
    }

    #[tokio::test]
    async fn a_language_switch_rewrites_the_session_file_through_the_loop() {
        let scratch = Scratch::new("fresh-session");
        let path = scratch
            .0
            .join("session.json")
            .to_string_lossy()
            .into_owned();
        let stale = session::SessionMessage::capture(
            &Message {
                parts: Vec::new(),
                role: Role::User,
                content: "stale turn".to_string(),
            },
            Some("You"),
        );
        session::save(&path, &[stale]).expect("the stale session writes");

        let mut terminal =
            Terminal::new(TestBackend::new(100, 30)).expect("a test terminal builds");
        let mut app = App::new();
        app.set_config(Config {
            base_url: String::new(),
            language: lang::Lang::EnUs,
            session_file: path.clone(),
            ..Config::default()
        });
        let mut keys: Vec<io::Result<Event>> = vec![Ok(Event::Key(press(KeyCode::F(2))))];
        for _ in 0..8 {
            keys.push(Ok(Event::Key(press(KeyCode::Down))));
        }
        keys.extend([
            Ok(Event::Key(press(KeyCode::Right))),
            Ok(Event::Key(press(KeyCode::Enter))),
            Ok(Event::Key(ctrl(KeyCode::Char('c')))),
        ]);

        event_loop(&mut terminal, &mut app, echo_agent(), stream::iter(keys))
            .await
            .expect("the loop runs to completion");

        assert_eq!(app.config().language, lang::Lang::EsMx);
        assert!(
            !app.messages
                .iter()
                .any(|message| message.content.contains("stale turn")),
            "the fresh-conversation wipe clears the live history"
        );
        let stored = std::fs::read_to_string(&path).expect("the session file reads");
        assert!(
            !stored.contains("stale turn"),
            "the fresh-conversation wipe rewrites the session file"
        );
        assert!(stored.contains("\"version\": 1"));
    }

    #[tokio::test]
    async fn a_request_over_budget_recaps_before_it_is_sent() {
        let mut app = App::new();
        app.set_config(Config {
            context_limit: NonZeroUsize::new(1028),
            ..Config::default()
        });
        for turn in 0..4 {
            app.push_message(Role::User, format!("q{turn}"));
            app.push_message(Role::Agent, format!("a{turn}"));
        }
        app.push_message(Role::User, "q4");
        app.begin(RequestId(0), "q4".to_string());

        let (tx, mut rx) = mpsc::channel(16);
        let handle = spawn_reply(&app, echo_agent(), tx, RequestId(0));
        handle.await.expect("the reply task finishes");

        let mut replaced = None;
        let mut result = None;
        while let Ok(reply) = rx.try_recv() {
            match reply {
                AgentReply::Compacted {
                    replaced: count, ..
                } => replaced = Some(count),
                AgentReply::Finished {
                    result: outcome, ..
                } => result = Some(outcome),
                AgentReply::Delta { .. }
                | AgentReply::Window { .. }
                | AgentReply::Notice { .. } => {}
            }
        }

        assert_eq!(replaced, Some(8), "the kept turn is the last one");
        assert!(
            matches!(result, Some(Ok(ref text)) if text == "echo: q4"),
            "the reply behind the recap answers the newest turn"
        );
    }

    /// The body llama.cpp answers when a prompt does not fit its window.
    const REFUSAL: &str = r#"{"error":{"code":400,"message":"request (4390 tokens) exceeds the available context size (4096 tokens), try increasing it","type":"exceed_context_size_error","n_prompt_tokens":4390,"n_ctx":4096}}"#;

    /// An agent that records each request history it receives, for request-copy tests.
    struct CaptureAgent {
        histories: Arc<std::sync::Mutex<Vec<Vec<Message>>>>,
    }

    impl Agent for CaptureAgent {
        fn send(&self, history: Vec<Message>) -> BoxStream<'_, Result<AgentChunk, AgentError>> {
            self.histories
                .lock()
                .expect("the capture lock")
                .push(history);
            stream::once(async { Ok(AgentChunk::Delta("ok".to_string())) }).boxed()
        }

        fn summarize(
            &self,
            _old: Vec<Message>,
            _reserve: usize,
            _window: Option<usize>,
        ) -> SummaryFuture<'_> {
            Box::pin(future::ready(SummaryOutcome {
                result: Err(AgentError::Response("unexpected recap".to_string())),
                retries: Vec::new(),
            }))
        }
    }

    /// An agent that refuses requests as too long for a while, answers afterwards, and
    /// always recaps when asked: the shape a forced recap is triggered on, and the one it
    /// can recover from.
    struct RefusingAgent {
        /// How many requests are refused before one is answered.
        refusals: usize,
        /// Text streamed ahead of the refusal, so a part-way reply can be tested.
        streamed: &'static str,
        sends: AtomicUsize,
    }

    impl Agent for RefusingAgent {
        fn send(&self, history: Vec<Message>) -> BoxStream<'_, Result<AgentChunk, AgentError>> {
            let turn = self.sends.fetch_add(1, Ordering::Relaxed);
            if turn < self.refusals {
                let partial = (!self.streamed.is_empty())
                    .then(|| Ok(AgentChunk::Delta(self.streamed.into())));
                let refused = Err(AgentError::Http {
                    status: 400,
                    body: REFUSAL.to_string(),
                });
                return stream::iter(partial.into_iter().chain([refused])).boxed();
            }
            let last = history
                .iter()
                .rev()
                .find(|message| message.role == Role::User)
                .map(|message| message.content.clone())
                .unwrap_or_default();
            stream::once(async move { Ok(AgentChunk::Delta(format!("answered {last}"))) }).boxed()
        }

        fn summarize(
            &self,
            old: Vec<Message>,
            _reserve: usize,
            _window: Option<usize>,
        ) -> SummaryFuture<'_> {
            let recap = format!("recap of {} turns", old.len());
            Box::pin(future::ready(SummaryOutcome {
                result: Ok((recap, None)),
                retries: Vec::new(),
            }))
        }
    }

    /// A refused request whose successful retry carries reasoning but no text. The forced
    /// recap must still commit because the typed part makes the reply non-empty.
    struct PartsOnlyAgent {
        sends: AtomicUsize,
    }

    impl Agent for PartsOnlyAgent {
        fn send(&self, _history: Vec<Message>) -> BoxStream<'_, Result<AgentChunk, AgentError>> {
            let turn = self.sends.fetch_add(1, Ordering::Relaxed);
            if turn == 0 {
                return stream::once(async {
                    Err(AgentError::Http {
                        status: 400,
                        body: REFUSAL.to_string(),
                    })
                })
                .boxed();
            }
            stream::iter([
                Ok(AgentChunk::Reasoning("thinking".to_string())),
                Ok(AgentChunk::Finish(FinishReason::Stop)),
            ])
            .boxed()
        }

        fn summarize(
            &self,
            _old: Vec<Message>,
            _reserve: usize,
            _window: Option<usize>,
        ) -> SummaryFuture<'_> {
            Box::pin(future::ready(SummaryOutcome {
                result: Ok(("forced recap".to_string(), None)),
                retries: Vec::new(),
            }))
        }
    }

    /// What one reply task sent the loop, counted rather than kept: the replies move out of
    /// the channel as they are sorted.
    struct Sent {
        compacted: usize,
        deltas: Vec<String>,
        /// How the request ended, `None` when it never reported an ending.
        ok: Option<bool>,
        /// Typed parts on the settled reply.
        parts: Vec<Part>,
    }

    async fn drive(app: &App, agent: Arc<dyn Agent>) -> Sent {
        let (tx, mut rx) = mpsc::channel(16);
        spawn_reply(app, agent, tx, RequestId(0))
            .await
            .expect("the reply task finishes");
        let mut sent = Sent {
            compacted: 0,
            deltas: Vec::new(),
            ok: None,
            parts: Vec::new(),
        };
        while let Ok(reply) = rx.try_recv() {
            match reply {
                AgentReply::Compacted { .. } => sent.compacted += 1,
                AgentReply::Delta { text, .. } => sent.deltas.push(text),
                AgentReply::Finished { result, parts, .. } => {
                    sent.ok = Some(result.is_ok());
                    sent.parts = parts;
                }
                AgentReply::Window { .. } | AgentReply::Notice { .. } => {}
            }
        }
        sent
    }

    /// A conversation comfortably under the summarize threshold, so nothing is recapped
    /// before the request goes out.
    fn roomy_app(limit: usize) -> App {
        let mut app = App::new();
        app.set_config(Config {
            context_limit: NonZeroUsize::new(limit),
            base_url: String::new(),
            ..Config::default()
        });
        for _ in 0..3 {
            app.push_message(Role::User, "x".repeat(400));
            app.push_message(Role::Agent, "y".repeat(400));
        }
        app.push_message(Role::User, "q".to_string());
        app
    }

    #[tokio::test]
    async fn recap_generation_is_transactional() {
        let mut app = App::new();
        app.set_config(Config {
            context_limit: NonZeroUsize::new(20_000),
            base_url: String::new(),
            ..Config::default()
        });
        for turn in 0..10 {
            app.push_message(Role::User, format!("q{turn} {}", "x".repeat(4000)));
            app.push_message(Role::Agent, format!("a{turn} {}", "y".repeat(4000)));
        }
        app.push_message(Role::User, "q-final".to_string());
        app.begin(RequestId(0), "q-final".to_string());

        let agent = Arc::new(RefusingAgent {
            refusals: 1,
            streamed: "",
            sends: AtomicUsize::new(0),
        });
        let (tx, mut rx) = mpsc::channel(32);
        spawn_reply(&app, agent, tx, RequestId(0))
            .await
            .expect("the reply task finishes");
        let mut replies = Vec::new();
        while let Ok(reply) = rx.try_recv() {
            replies.push(reply);
        }
        let generations: Vec<RecapGeneration> = replies
            .iter()
            .filter_map(|reply| match reply {
                AgentReply::Compacted { generation, .. } => Some(*generation),
                _ => None,
            })
            .collect();
        assert_eq!(
            generations.len(),
            2,
            "proactive and forced recaps both announce"
        );
        assert_eq!(
            generations[1].0,
            generations[0].0 + 1,
            "the forced recap follows the proactive generation"
        );

        for reply in replies {
            apply_reply(&mut app, reply);
        }
        assert_eq!(
            app.compactions().0,
            generations[1].0 + 1,
            "both generation-fenced recaps commit"
        );
        assert_eq!(
            app.messages.first().map(|message| message.content.as_str()),
            Some("recap of 2 turns"),
            "the forced recap replaces the proactive summary"
        );

        let mut blocked = App::new();
        for _ in 0..3 {
            blocked.recap_failed();
        }
        let epoch = blocked.backend_epoch();
        let stale = RecapGeneration(blocked.compactions().0 + 1);
        apply_reply(
            &mut blocked,
            AgentReply::Compacted {
                summary: "stale".to_string(),
                replaced: 1,
                generation: stale,
                epoch,
            },
        );
        assert!(
            blocked.recap_blocked(),
            "a stale Compacted does not reset recap failures"
        );

        let mut recovered = App::new();
        for _ in 0..3 {
            recovered.recap_failed();
        }
        recovered.push_message(Role::User, "old".to_string());
        let generation = recovered.compactions();
        let epoch = recovered.backend_epoch();
        apply_reply(
            &mut recovered,
            AgentReply::Compacted {
                summary: "fresh".to_string(),
                replaced: 1,
                generation,
                epoch,
            },
        );
        assert!(
            !recovered.recap_blocked(),
            "a nonzero apply resets recap failures"
        );
    }

    #[tokio::test]
    async fn parts_only_forced_retry_commits_recap() {
        let app = roomy_app(20_000);
        let agent = Arc::new(PartsOnlyAgent {
            sends: AtomicUsize::new(0),
        });

        let sent = drive(&app, agent).await;

        assert_eq!(
            sent.compacted, 1,
            "a parts-only successful retry commits its pending recap"
        );
        assert_eq!(sent.ok, Some(true));
        assert!(
            sent.parts.iter().any(|part| matches!(
                part,
                Part::Reasoning { text } if text == "thinking"
            )),
            "the settled reply retains its typed reasoning part"
        );
    }

    #[tokio::test]
    async fn a_request_refused_as_too_long_is_recapped_and_sent_once_more() {
        let app = roomy_app(20_000);
        let agent = RefusingAgent {
            refusals: 1,
            streamed: "",
            sends: AtomicUsize::new(0),
        };

        let sent = drive(&app, Arc::new(agent)).await;

        assert_eq!(
            sent.compacted, 1,
            "a refusal is answered with one forced recap"
        );
        assert_eq!(
            sent.deltas,
            vec!["answered q".to_string()],
            "the retry answers the newest turn"
        );
        assert_eq!(sent.ok, Some(true));
    }

    #[tokio::test]
    async fn a_forced_recap_is_forced_once_however_often_the_endpoint_refuses() {
        let app = roomy_app(20_000);
        let agent = Arc::new(RefusingAgent {
            refusals: 9,
            streamed: "",
            sends: AtomicUsize::new(0),
        });

        let sent = drive(&app, Arc::clone(&agent) as Arc<dyn Agent>).await;

        assert_eq!(
            agent.sends.load(Ordering::Relaxed),
            2,
            "one retry, not a loop of them"
        );
        assert_eq!(
            sent.compacted, 0,
            "a failed retry never commits the recap it was built from"
        );
        assert_eq!(
            sent.ok,
            Some(false),
            "the second refusal is what the user sees"
        );
    }

    #[tokio::test]
    async fn a_reply_that_streamed_before_the_refusal_is_not_sent_twice() {
        let app = roomy_app(20_000);
        let agent = RefusingAgent {
            refusals: 1,
            streamed: "part ",
            sends: AtomicUsize::new(0),
        };

        let sent = drive(&app, Arc::new(agent)).await;

        assert_eq!(sent.deltas, vec!["part ".to_string()]);
        assert_eq!(
            sent.compacted, 0,
            "text already on screen belongs to the attempt that failed"
        );
        assert_eq!(sent.ok, Some(false));
    }

    #[test]
    fn a_refusal_is_forced_only_when_a_budget_exists_and_the_size_is_the_problem() {
        let refused = AgentError::Http {
            status: 400,
            body: REFUSAL.to_string(),
        };
        let history = vec![Message {
            parts: Vec::new(),
            role: Role::User,
            content: "q".to_string(),
        }];
        assert!(
            !worth_forcing(&refused, None, &history, None),
            "with no budget there is no tail to keep and no cap for the recap"
        );
        assert!(worth_forcing(&refused, Some(20_000), &history, None));

        // A status alone is not context evidence on a 400. The same ceiling with a 413
        // is the deliberately narrow status-only fallback.
        let unnamed = AgentError::Http {
            status: 400,
            body: "{}".to_string(),
        };
        let big = vec![Message {
            parts: Vec::new(),
            role: Role::User,
            content: "x".repeat(8_000),
        }];
        assert!(
            !worth_forcing(&unnamed, Some(1_000), &big, None),
            "a status-only 400 does not spend a recap"
        );
        let too_large = AgentError::Http {
            status: 413,
            body: "{}".to_string(),
        };
        assert!(
            worth_forcing(&too_large, Some(2_000), &big, None),
            "413 at the estimated ceiling is the status-only fallback"
        );
        assert!(
            !worth_forcing(&too_large, Some(100_000), &big, None),
            "a refusal well under budget is some other failure"
        );
    }

    #[tokio::test]
    async fn context_failures_are_selective_and_forced_recap_is_atomic() {
        let history = vec![Message {
            parts: Vec::new(),
            role: Role::User,
            content: "x".repeat(8_000),
        }];
        let explicit = AgentError::Http {
            status: 400,
            body: REFUSAL.to_string(),
        };
        assert!(worth_forcing(&explicit, Some(20_000), &history, None));
        for status in [401, 403, 429] {
            let error = AgentError::Http {
                status,
                body: REFUSAL.to_string(),
            };
            assert!(
                !worth_forcing(&error, Some(1_000), &history, None),
                "auth/rate-limit status {status} never triggers a recap"
            );
        }
        let typed = AgentError::Http {
            status: 422,
            body: r#"{"error":{"code":"context_length_exceeded","type":"invalid_request_error","param":"messages"}}"#.to_string(),
        };
        assert!(
            worth_forcing(&typed, Some(2_000), &history, None),
            "structured context evidence at the ceiling is validated"
        );
        let malformed = AgentError::Http {
            status: 422,
            body: "not json".to_string(),
        };
        assert!(!worth_forcing(&malformed, Some(1_000), &history, None));

        let app = roomy_app(20_000);
        let recovered = RefusingAgent {
            refusals: 1,
            streamed: "",
            sends: AtomicUsize::new(0),
        };
        let sent = drive(&app, Arc::new(recovered)).await;
        assert_eq!(sent.compacted, 1, "a successful retry commits once");
        assert_eq!(sent.ok, Some(true));

        let failed = RefusingAgent {
            refusals: 9,
            streamed: "",
            sends: AtomicUsize::new(0),
        };
        let sent = drive(&app, Arc::new(failed)).await;
        assert_eq!(
            sent.compacted, 0,
            "a failed retry leaves the original history untouched"
        );
        assert_eq!(sent.ok, Some(false));
    }

    #[tokio::test]
    async fn unsafe_context_budgets_are_safe() {
        let huge = format!("opening {} closing", "x".repeat(4000));
        let mut app = App::new();
        app.set_config(Config {
            context_limit: NonZeroUsize::new(200),
            ..Config::default()
        });
        app.push_message(Role::User, "old");
        app.push_message(Role::Agent, "answer");
        app.push_message(Role::User, huge.clone());
        app.begin(RequestId(0), huge.clone());
        let history = app.history();
        assert!(
            !should_compact(&history, 200, None),
            "a budget below its recap reserve never plans a recap"
        );
        assert!(!recap_available(200));
        assert!(!recap_available(1027));
        assert!(recap_available(1028));
        assert!(recap_available(2048));

        let mut unlimited = App::new();
        unlimited.set_config(Config {
            context_limit: None,
            ..Config::default()
        });
        unlimited.set_context_window(0);
        assert_eq!(
            unlimited.context_window(),
            None,
            "a zero endpoint window is not stored"
        );
        unlimited.set_context_window(4096);
        assert_eq!(
            unlimited.effective_limit(),
            None,
            "an explicit unlimited zero remains unlimited"
        );
        unlimited.set_context_window(0);
        assert_eq!(unlimited.context_window(), None);

        let histories = Arc::new(std::sync::Mutex::new(Vec::new()));
        let agent = Arc::new(CaptureAgent {
            histories: Arc::clone(&histories),
        });
        let sent = drive(&app, agent).await;
        assert_eq!(sent.compacted, 0, "no recap is planned at a tiny budget");
        assert_eq!(sent.ok, Some(true), "request-only trim still answers");
        let histories = histories.lock().expect("the capture lock");
        assert_eq!(histories.len(), 1, "the trimmed request is sent once");
        assert!(estimate_tokens(&histories[0]) <= 200);
        assert!(
            histories[0]
                .last()
                .expect("a turn")
                .content
                .contains("tokens omitted")
        );
        assert_eq!(app.messages.last().expect("a turn").content, huge);
    }

    #[tokio::test]
    async fn lone_oversized_request_uses_request_only_trim() {
        let huge = format!("opening {} closing", "x".repeat(4000));
        let mut app = App::new();
        app.set_config(Config {
            context_limit: NonZeroUsize::new(200),
            ..Config::default()
        });
        app.push_message(Role::User, huge.clone());
        app.begin(RequestId(0), huge.clone());
        let histories = Arc::new(std::sync::Mutex::new(Vec::new()));
        let agent = Arc::new(CaptureAgent {
            histories: Arc::clone(&histories),
        });
        let (tx, mut rx) = mpsc::channel(16);
        spawn_reply(&app, agent, tx, RequestId(0))
            .await
            .expect("the reply task finishes");

        let mut noticed = false;
        let mut finished = false;
        while let Ok(reply) = rx.try_recv() {
            match reply {
                AgentReply::Notice { text, .. } => {
                    noticed = text.contains("omitted") && text.contains("unchanged");
                }
                AgentReply::Finished { result, .. } => finished = result.is_ok(),
                AgentReply::Delta { .. }
                | AgentReply::Compacted { .. }
                | AgentReply::Window { .. } => {}
            }
        }
        assert!(noticed, "the localized request-trim notice is visible");
        assert!(finished, "the trimmed request gets a reply");
        let histories = histories.lock().expect("the capture lock");
        assert_eq!(histories.len(), 1, "the request is sent once");
        assert!(estimate_tokens(&histories[0]) <= 200);
        assert!(histories[0][0].content.contains("tokens omitted"));
        assert_eq!(app.messages[0].content, huge, "stored history is untouched");
    }

    #[tokio::test]
    async fn request_trim_failure_is_localized() {
        for language in [lang::Lang::EnUs, lang::Lang::EsMx] {
            let expected = lang::texts(language).notice_request_trim_failed;
            let mut app = App::new();
            app.set_config(Config {
                language,
                context_limit: NonZeroUsize::new(1),
                ..Config::default()
            });
            let huge = "x".repeat(4000);
            app.push_message(Role::User, huge.clone());
            app.begin(RequestId(0), huge);
            let (tx, mut rx) = mpsc::channel(16);
            spawn_reply(&app, echo_agent(), tx, RequestId(0))
                .await
                .expect("the reply task finishes");

            let mut errors = Vec::new();
            while let Ok(reply) = rx.try_recv() {
                if let AgentReply::Finished {
                    result: Err(AgentError::Response(message)),
                    ..
                } = reply
                {
                    errors.push(message);
                }
            }
            assert_eq!(errors, vec![expected.to_string()]);
        }
    }

    #[tokio::test]
    async fn entering_echo_mode_reports_placeholder_note_after_reconfigure() {
        let mut terminal =
            Terminal::new(TestBackend::new(100, 30)).expect("a test terminal builds");
        let mut app = App::new();
        let base_url_len = app.config().base_url.len();
        let mut keys: Vec<io::Result<Event>> = vec![Ok(Event::Key(press(KeyCode::F(2))))];
        for _ in 0..base_url_len {
            keys.push(Ok(Event::Key(press(KeyCode::Backspace))));
        }
        keys.extend([
            Ok(Event::Key(press(KeyCode::Enter))),
            // A second rebuild stays in echo; it must not repeat the placeholder note.
            Ok(Event::Key(press(KeyCode::F(2)))),
            Ok(Event::Key(press(KeyCode::Down))),
            Ok(Event::Key(press(KeyCode::Char('x')))),
            Ok(Event::Key(press(KeyCode::Enter))),
            Ok(Event::Key(ctrl(KeyCode::Char('c')))),
        ]);

        event_loop(&mut terminal, &mut app, echo_agent(), stream::iter(keys))
            .await
            .expect("the loop runs to completion");

        assert!(!app.config().endpoint_configured());
        assert_eq!(app.config().model, "Localx", "the unrelated rebuild ran");
        let note = lang::texts(lang::Lang::EnUs).placeholder_note;
        assert_eq!(
            app.messages
                .iter()
                .filter(|message| message.content == note)
                .count(),
            1,
            "entering echo reports once, not on every rebuild"
        );
    }

    #[tokio::test]
    async fn typing_and_enter_render_a_visible_turn_through_the_loop() {
        let mut terminal =
            Terminal::new(TestBackend::new(100, 30)).expect("a test terminal builds");
        let mut app = App::new();
        let keys: Vec<io::Result<Event>> = vec![
            Ok(Event::Key(press(KeyCode::Char('h')))),
            Ok(Event::Key(press(KeyCode::Char('i')))),
            Ok(Event::Key(press(KeyCode::Enter))),
            Ok(Event::Key(ctrl(KeyCode::Char('c')))),
        ];

        event_loop(&mut terminal, &mut app, echo_agent(), stream::iter(keys))
            .await
            .expect("the loop runs to completion");

        let drawn = screen(&terminal);
        assert!(
            drawn.contains("hi"),
            "typed + entered text must be on screen:\n{drawn}"
        );
        assert!(
            drawn.contains("You"),
            "the turn carries the user's label:\n{drawn}"
        );
        assert!(app.quit, "Ctrl-C ends the loop");
    }

    #[tokio::test]
    async fn bracketed_paste_reaches_the_focused_editor() {
        let mut terminal =
            Terminal::new(TestBackend::new(100, 30)).expect("a test terminal builds");
        let mut app = App::new();
        let events = vec![
            Ok(Event::Paste("pasted\r\nline".to_string())),
            Ok(Event::Key(ctrl(KeyCode::Char('c')))),
        ];
        event_loop(&mut terminal, &mut app, echo_agent(), stream::iter(events))
            .await
            .expect("the loop runs to completion");
        assert_eq!(app.input, "pasted\nline");
        assert!(screen(&terminal).contains("pasted"));
    }

    #[tokio::test]
    async fn a_bad_input_event_becomes_a_system_turn_through_the_loop() {
        let mut terminal =
            Terminal::new(TestBackend::new(100, 30)).expect("a test terminal builds");
        let mut app = App::new();
        let keys: Vec<io::Result<Event>> = vec![
            Err(io::Error::other("the input went away")),
            Ok(Event::Key(ctrl(KeyCode::Char('c')))),
        ];

        event_loop(&mut terminal, &mut app, echo_agent(), stream::iter(keys))
            .await
            .expect("a bad event does not end the loop");

        let drawn = screen(&terminal);
        assert!(
            drawn.contains("input error"),
            "a bad event surfaces as a notice:\n{drawn}"
        );
        assert!(
            drawn.contains("input went away"),
            "and names the cause:\n{drawn}"
        );
    }

    /// A scratch directory that removes itself, so a failing assertion still leaves
    /// nothing behind.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(label: &str) -> Self {
            static COUNTER: AtomicUsize = AtomicUsize::new(0);
            let dir = std::env::temp_dir().join(format!(
                "d-persona-{label}-{}-{}",
                std::process::id(),
                COUNTER.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&dir).expect("the scratch directory is created");
            Self(dir)
        }

        fn write(&self, name: &str, contents: &str) {
            std::fs::write(self.0.join(name), contents).expect("a scratch file is written");
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[tokio::test]
    async fn f3_then_enter_commits_a_character_through_the_loop() {
        let scratch = Scratch::new("loop-characters");
        scratch.write(
            "solo.json",
            r#"{"name":"Solo","description":"Alone in the dark.","scenario":"The door behind you is gone."}"#,
        );

        let mut terminal =
            Terminal::new(TestBackend::new(100, 30)).expect("a test terminal builds");
        let mut app = App::new();
        app.set_config(Config {
            characters_dir: scratch.0.to_string_lossy().into_owned(),
            ..Config::default()
        });
        confirm_characters_dir(&mut app);
        let (scan_notification_tx, mut scan_notification_rx) = mpsc::channel(1);
        let first = stream::iter(vec![Ok::<_, io::Error>(Event::Key(press(KeyCode::F(3))))]);
        let wait_for_picker = stream::once(async move {
            let _ = scan_notification_rx.recv().await;
            Ok::<_, io::Error>(Event::Key(press(KeyCode::Down)))
        });
        let rest = stream::iter(vec![
            Ok(Event::Key(press(KeyCode::Enter))),
            Ok(Event::Key(press(KeyCode::Down))),
            Ok(Event::Key(press(KeyCode::Enter))),
            Ok(Event::Key(ctrl(KeyCode::Char('c')))),
        ]);
        let keys = first.chain(wait_for_picker).chain(rest).boxed();

        event_loop_with_scan_notifications(
            &mut terminal,
            &mut app,
            echo_agent(),
            keys,
            scan_notification_tx,
        )
        .await
        .expect("the loop runs to completion");

        let drawn = screen(&terminal);
        assert!(
            drawn.contains("character: Solo · scenario: The door behind you is gone."),
            "the notice names the scenario the picker's row chose:\n{drawn}",
        );
        assert!(
            !drawn.contains("You are Solo"),
            "the persona itself is never drawn:\n{drawn}"
        );
        assert!(
            app.persona()
                .expect("a persona")
                .contains("Alone in the dark.")
        );
        assert!(
            app.persona()
                .expect("a persona")
                .contains("Scenario: The door behind you is gone."),
            "a one-scenario card's own scenario reaches the prompt through the loop",
        );
        assert!(app.quit, "Ctrl-C ends the loop");
    }

    #[tokio::test]
    async fn interactive_card_scans_yield_to_input_and_replies() {
        let scratch = Scratch::new("blocked-scan");
        let (started_tx, mut started_rx) = mpsc::channel(1);
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let release_rx = Arc::new(std::sync::Mutex::new(release_rx));
        let scan: ScanRunner = Arc::new(move |dir: &Path| {
            let _ = started_tx.try_send(());
            let _ = release_rx
                .lock()
                .expect("the release lock is not poisoned")
                .recv();
            character::scan_characters(dir)
        });

        let mut terminal =
            Terminal::new(TestBackend::new(100, 30)).expect("a test terminal builds");
        let mut app = App::new();
        app.set_config(Config {
            base_url: String::new(),
            characters_dir: scratch.0.to_string_lossy().into_owned(),
            ..Config::default()
        });
        confirm_characters_dir(&mut app);
        let (scan_notification_tx, _scan_notification_rx) = mpsc::channel(1);
        let (reply_tx, mut reply_rx) = mpsc::channel(1);
        let first = stream::iter(vec![Ok::<_, io::Error>(Event::Key(press(KeyCode::F(3))))]);
        let wait_for_blocked_scan = stream::once(async move {
            let _ = started_rx.recv().await;
            Ok::<_, io::Error>(Event::Key(press(KeyCode::Char('h'))))
        });
        let input = stream::iter(vec![
            Ok(Event::Key(press(KeyCode::Char('i')))),
            Ok(Event::Key(press(KeyCode::Enter))),
        ]);
        let quit = stream::once(async move {
            let _ = reply_rx.recv().await;
            let _ = release_tx.send(());
            Ok::<_, io::Error>(Event::Key(ctrl(KeyCode::Char('c'))))
        });
        let keys = first
            .chain(wait_for_blocked_scan)
            .chain(input)
            .chain(quit)
            .boxed();

        event_loop_with_scan_and_reply_notifications(
            &mut terminal,
            &mut app,
            echo_agent(),
            keys,
            scan,
            scan_notification_tx,
            reply_tx,
        )
        .await
        .expect("the loop remains responsive while the scan is blocked");
        assert!(
            app.messages
                .iter()
                .any(|message| message.role == Role::User && message.content == "hi"),
            "typing and Enter were handled while the directory read was blocked"
        );
        assert!(
            app.messages
                .iter()
                .any(|message| message.role == Role::Agent && message.content == "echo: hi"),
            "the reply was applied while the directory read was blocked"
        );

        // Two completed scans can arrive in either order. Only the newest generation
        // may open a picker or install its Me card; the older result is a no-op.
        let old = Scratch::new("scan-old");
        old.write("old.json", r#"{"name":"Old","description":"old"}"#);
        let new = Scratch::new("scan-new");
        new.write("new.json", r#"{"name":"New","description":"new"}"#);
        let (scan_tx, mut scan_rx) = mpsc::channel(4);
        let mut generation = 0_u64;
        let mut tasks = HashMap::new();
        let scan_runner = default_scan_runner();
        request_scan(
            old.0.clone(),
            ScanPurpose::Picker,
            &mut generation,
            &mut tasks,
            &scan_tx,
            &scan_runner,
        );
        request_scan(
            new.0.clone(),
            ScanPurpose::Picker,
            &mut generation,
            &mut tasks,
            &scan_tx,
            &scan_runner,
        );
        let first = scan_rx.recv().await.expect("the first scan result");
        let second = scan_rx.recv().await.expect("the second scan result");
        let (older, newer) = if first.dir == old.0 {
            (first, second)
        } else {
            (second, first)
        };
        assert_eq!(older.generation, 1);
        assert_eq!(newer.generation, 2);
        let mut scan_app = App::new();
        let mut scan_agent = echo_agent();
        assert!(
            !apply_scan_if_current(
                &mut scan_app,
                &mut scan_agent,
                older,
                generation,
                &mut tasks,
            ),
            "the older result is rejected"
        );
        assert!(scan_app.char_screen().is_none());
        assert!(
            apply_scan_if_current(
                &mut scan_app,
                &mut scan_agent,
                newer,
                generation,
                &mut tasks,
            ),
            "the newest result is applied"
        );
        let picker = scan_app.char_screen().expect("the newest scan opens");
        assert_eq!(picker.characters().len(), 1);
        assert_eq!(picker.characters()[0].name, "New");
    }
}
