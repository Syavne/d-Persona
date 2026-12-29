//! The settings a run edits at any time: what the environment seeds at startup and
//! what the F2 screen changes from then on — the endpoint and the character directory
//! alike.
//!
//! Every setting has a default, so `DP_*` variables stay optional: an unset or
//! blank variable falls back to the default below. The F2 screen edits a draft copy
//! of the live [`Config`]; the event loop rebuilds the backend from whatever the
//! draft commits, so a setting change takes effect on the next request.

use std::fmt;
use std::num::NonZeroUsize;
use std::path::{Component, Path, PathBuf};

use crate::lang::{self, Lang, Texts};

/// Base URL applied when `DP_BASE_URL` is unset or blank.
pub const DEFAULT_BASE_URL: &str = "http://localhost:9931/v1";
/// Model name applied when `DP_MODEL` is unset or blank.
pub const DEFAULT_MODEL: &str = "Local";
/// Bearer token applied when `DP_API_KEY` is unset or blank; blank omits the
/// `Authorization` header, so the default sends no credential.
pub const DEFAULT_API_KEY: &str = "";
/// SSE streaming applied when `DP_STREAM` is unset; only the off-words below turn
/// it off.
pub const DEFAULT_STREAM: bool = true;
/// Token budget applied when `DP_CONTEXT_LIMIT` is unset; `None` means unlimited,
/// i.e. no auto-summarizing.
pub const DEFAULT_CONTEXT_LIMIT: Option<NonZeroUsize> = None;
/// The user's actor label applied when `DP_USER_NAME` is unset or blank.
pub const DEFAULT_USER_NAME: &str = "You";
/// The agent's actor label applied when `DP_AGENT_NAME` is unset or blank; a
/// character in play replaces it, so this is the name the agent uses while it plays
/// itself — and the heading the F4 persona screen shows when it does.
pub const DEFAULT_AGENT_NAME: &str = "Persona";
/// Character directory applied when `DP_CHARACTERS_DIR` is unset or blank. Blank
/// leaves the F3 picker off, so — unlike the two name rows — a cleared row is the
/// setting itself and never falls back to anything. A startup that names nothing starts
/// from the working directory's own `agents` or `characters` instead, before this default
/// is what remains.
pub const DEFAULT_CHARACTERS_DIR: &str = "";
/// The interface language applied when `DP_LANG` is unset or blank. `Auto` reads the
/// run's locale once, in [`Config::from_env`]; from then on a stored `Auto` — only a
/// mid-run row change can leave one — reads as English (US).
pub const DEFAULT_LANGUAGE: Lang = Lang::Auto;
/// How a card's picture is drawn when `DP_PORTRAIT` is unset or blank: braille dots,
/// the finest reduction a terminal cell offers without a graphics protocol.
pub const DEFAULT_PORTRAIT: PortraitMode = PortraitMode::Braille;

/// How a card's picture is drawn behind the history: the two reductions this app can
/// make in a cell, plus off.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PortraitMode {
    /// A braille pattern per cell: 2 by 4 square dots, the art sampled at eight times
    /// the resolution a single glyph allows. The default.
    Braille,
    /// The watermark this app drew before braille: one block glyph per cell, its
    /// depth the fraction of the cell the glyph fills.
    Blocks,
    /// No picture at all.
    Off,
}

impl PortraitMode {
    /// The order the F2 row cycles through, finest first.
    pub const ORDER: [PortraitMode; 3] = [
        PortraitMode::Braille,
        PortraitMode::Blocks,
        PortraitMode::Off,
    ];

    /// Legacy row/cycle helper: `blocks` selects block glyphs, `off` (or `none`) selects
    /// no picture, and an unknown token falls back to [`PortraitMode::Braille`]. Startup
    /// and F2 commits use `parse_token` through `try_apply`, which rejects invalid
    /// non-blank values instead of using this fallback.
    #[must_use]
    pub fn from_token(raw: &str) -> Self {
        Self::parse_token(raw).unwrap_or(PortraitMode::Braille)
    }

    /// Parse a portrait token without hiding a typo behind the default. The legacy
    /// aliases remain valid; an unknown non-blank token is an error to the caller.
    #[must_use]
    pub fn parse_token(raw: &str) -> Option<Self> {
        match raw.trim().to_lowercase().as_str() {
            "" | "braille" => Some(PortraitMode::Braille),
            "blocks" | "block" | "glyphs" => Some(PortraitMode::Blocks),
            "off" | "none" => Some(PortraitMode::Off),
            _ => None,
        }
    }

    /// The row's and the summary's text for this mode: a machine-readable token,
    /// deliberately never translated, the way the language row's codes are not.
    #[must_use]
    pub fn token(self) -> &'static str {
        match self {
            PortraitMode::Braille => "braille",
            PortraitMode::Blocks => "blocks",
            PortraitMode::Off => "off",
        }
    }

    /// The mode one step forward in [`PortraitMode::ORDER`], wrapping.
    #[must_use]
    pub fn next(self) -> Self {
        Self::ORDER[(Self::ORDER
            .iter()
            .position(|mode| *mode == self)
            .unwrap_or(0)
            + 1)
            % Self::ORDER.len()]
    }

    /// The mode one step back in [`PortraitMode::ORDER`], wrapping.
    #[must_use]
    pub fn previous(self) -> Self {
        let index = Self::ORDER
            .iter()
            .position(|mode| *mode == self)
            .unwrap_or(0);
        Self::ORDER[(index + Self::ORDER.len() - 1) % Self::ORDER.len()]
    }
}

/// The retry policy for rate-limited or unavailable responses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RetryPolicy {
    /// Never retry: a 429/503 fails like any other error. The default.
    #[default]
    Off,
    /// Retry at most once on HTTP 429 or 503 carrying a numeric `Retry-After` of at
    /// most 30 seconds, decided from the status and headers before any body text is
    /// consumed. A policy-eligible response whose delay is missing, an HTTP date,
    /// invalid, negative, or over the cap is skipped with a visible notice.
    Bounded,
}

impl RetryPolicy {
    /// The order the F2 row cycles through.
    pub const ORDER: [RetryPolicy; 2] = [RetryPolicy::Off, RetryPolicy::Bounded];

    /// Legacy row/cycle helper: an unknown token falls back to [`RetryPolicy::Off`].
    /// Startup and F2 commits use `parse_token` through `try_apply`, which rejects an
    /// invalid non-blank value instead of using this fallback.
    #[must_use]
    pub fn from_token(raw: &str) -> Self {
        Self::parse_token(raw).unwrap_or(RetryPolicy::Off)
    }

    /// Parse a retry token without hiding a typo behind the default. Blank reads as
    /// the default; an unknown non-blank token is an error to the caller.
    #[must_use]
    pub fn parse_token(raw: &str) -> Option<Self> {
        match raw.trim().to_lowercase().as_str() {
            "" | "off" => Some(RetryPolicy::Off),
            "bounded" => Some(RetryPolicy::Bounded),
            _ => None,
        }
    }

    /// The row's and the summary's text for this policy: a machine-readable token,
    /// deliberately never translated, the way the language row's codes are not.
    #[must_use]
    pub fn token(self) -> &'static str {
        match self {
            RetryPolicy::Off => "off",
            RetryPolicy::Bounded => "bounded",
        }
    }

    /// The policy one step forward in [`RetryPolicy::ORDER`], wrapping.
    #[must_use]
    pub fn next(self) -> Self {
        Self::ORDER[(Self::ORDER
            .iter()
            .position(|policy| *policy == self)
            .unwrap_or(0)
            + 1)
            % Self::ORDER.len()]
    }

    /// The policy one step back in [`RetryPolicy::ORDER`], wrapping.
    #[must_use]
    pub fn previous(self) -> Self {
        let index = Self::ORDER
            .iter()
            .position(|policy| *policy == self)
            .unwrap_or(0);
        Self::ORDER[(index + Self::ORDER.len() - 1) % Self::ORDER.len()]
    }
}

/// The connect, read, and plain timeouts in milliseconds and the retry policy a run
/// starts with when no `DP_*` variable is set. A timeout is a positive decimal number
/// of milliseconds in `1..=MAX_TIMEOUT_MS`; blank keeps the default, and zero,
/// negative, non-numeric, or over-range values are rejected.
pub const DEFAULT_CONNECT_TIMEOUT_MS: u64 = 10_000;
pub const DEFAULT_READ_TIMEOUT_MS: u64 = 60_000;
pub const DEFAULT_PLAIN_TIMEOUT_MS: u64 = 300_000;
/// The largest timeout a setting may carry: one day in milliseconds.
pub const MAX_TIMEOUT_MS: u64 = 86_400_000;
pub const DEFAULT_RETRY_POLICY: RetryPolicy = RetryPolicy::Off;

/// One setting the F2 screen shows and edits. The order of [`Field::ORDER`] is the
/// order the screen lists them in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Field {
    BaseUrl,
    Model,
    ApiKey,
    Stream,
    ContextLimit,
    UserName,
    AgentName,
    CharactersDir,
    Language,
    Portrait,
    ConnectTimeout,
    ReadTimeout,
    PlainTimeout,
    RetryPolicy,
    SessionFile,
    ExportFile,
}

/// A rejected non-blank setting. Only the validated fields produce this error, so its
/// value is safe to show; credentials never enter it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConfigErrorKind {
    InvalidValue,
    SessionExportCollision,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigError {
    pub field: Field,
    pub value: String,
    pub kind: ConfigErrorKind,
}

impl ConfigError {
    fn invalid(field: Field, value: &str) -> Self {
        Self {
            field,
            value: value.to_string(),
            kind: ConfigErrorKind::InvalidValue,
        }
    }

    fn session_export_collision() -> Self {
        Self {
            field: Field::ExportFile,
            value: String::new(),
            kind: ConfigErrorKind::SessionExportCollision,
        }
    }

    /// Localize the rejection without changing the machine-readable setting name.
    #[must_use]
    pub fn message(&self, texts: &Texts) -> String {
        match self.kind {
            ConfigErrorKind::InvalidValue => {
                let field = self.field.label(texts);
                lang::fill(texts.config_invalid, &[&field, &self.value])
            }
            ConfigErrorKind::SessionExportCollision => {
                texts.notice_session_export_collision.to_string()
            }
        }
    }
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.kind {
            ConfigErrorKind::InvalidValue => {
                write!(f, "invalid {:?} value: {}", self.field, self.value)
            }
            ConfigErrorKind::SessionExportCollision => {
                f.write_str("session and export paths must differ")
            }
        }
    }
}

impl std::error::Error for ConfigError {}

impl Field {
    /// The fields in screen order.
    pub const ORDER: [Field; 16] = [
        Field::BaseUrl,
        Field::Model,
        Field::ApiKey,
        Field::Stream,
        Field::ContextLimit,
        Field::UserName,
        Field::AgentName,
        Field::CharactersDir,
        Field::Language,
        Field::Portrait,
        Field::ConnectTimeout,
        Field::ReadTimeout,
        Field::PlainTimeout,
        Field::RetryPolicy,
        Field::SessionFile,
        Field::ExportFile,
    ];

    /// The environment variable that seeds this field.
    #[must_use]
    pub fn env_key(self) -> &'static str {
        match self {
            Field::BaseUrl => "DP_BASE_URL",
            Field::Model => "DP_MODEL",
            Field::ApiKey => "DP_API_KEY",
            Field::Stream => "DP_STREAM",
            Field::ContextLimit => "DP_CONTEXT_LIMIT",
            Field::UserName => "DP_USER_NAME",
            Field::AgentName => "DP_AGENT_NAME",
            Field::CharactersDir => "DP_CHARACTERS_DIR",
            Field::Language => "DP_LANG",
            Field::Portrait => "DP_PORTRAIT",
            Field::ConnectTimeout => "DP_CONNECT_TIMEOUT_MS",
            Field::ReadTimeout => "DP_READ_TIMEOUT_MS",
            Field::PlainTimeout => "DP_PLAIN_TIMEOUT_MS",
            Field::RetryPolicy => "DP_RETRY_POLICY",
            Field::SessionFile => "DP_SESSION_FILE",
            Field::ExportFile => "DP_EXPORT_FILE",
        }
    }

    /// The label the configuration screen shows for this field, in the language the
    /// run's [`Texts`] speaks.
    #[must_use]
    pub fn label(self, texts: &Texts) -> &'static str {
        match self {
            Field::BaseUrl => texts.label_base_url,
            Field::Model => texts.label_model,
            Field::ApiKey => texts.label_api_key,
            Field::Stream => texts.label_stream,
            Field::ContextLimit => texts.label_context_limit,
            Field::UserName => texts.label_user_name,
            Field::AgentName => texts.label_agent_name,
            Field::CharactersDir => texts.label_characters_dir,
            Field::Language => texts.label_language,
            Field::Portrait => texts.label_portrait,
            Field::ConnectTimeout => texts.label_connect_timeout,
            Field::ReadTimeout => texts.label_read_timeout,
            Field::PlainTimeout => texts.label_plain_timeout,
            Field::RetryPolicy => texts.label_retry_policy,
            Field::SessionFile => texts.label_session_file,
            Field::ExportFile => texts.label_export_file,
        }
    }

    /// Whether the field is edited by typing. The stream toggle, the language row,
    /// the portrait row and the retry policy row are cycled by the arrows instead, so
    /// a stray keystroke cannot leave any of them in a state that parses to nothing.
    #[must_use]
    pub fn is_text(self) -> bool {
        !matches!(
            self,
            Field::Stream | Field::Language | Field::Portrait | Field::RetryPolicy
        )
    }

    /// The field's value as editable text.
    fn text(self, config: &Config) -> String {
        match self {
            Field::BaseUrl => config.base_url.clone(),
            Field::Model => config.model.clone(),
            Field::ApiKey => config.api_key.clone(),
            Field::Stream => stream_text(config.stream).to_string(),
            Field::ContextLimit => config
                .context_limit
                .map_or_else(|| "0".to_string(), |limit| limit.get().to_string()),
            Field::UserName => config.user_name.clone(),
            Field::AgentName => config.agent_name.clone(),
            Field::CharactersDir => config.characters_dir.clone(),
            Field::Language => config.language.token().to_string(),
            Field::Portrait => config.portrait.token().to_string(),
            Field::ConnectTimeout => config.connect_timeout_ms.to_string(),
            Field::ReadTimeout => config.read_timeout_ms.to_string(),
            Field::PlainTimeout => config.plain_timeout_ms.to_string(),
            Field::RetryPolicy => config.retry_policy.token().to_string(),
            Field::SessionFile => config.session_file.clone(),
            Field::ExportFile => config.export_file.clone(),
        }
    }

    /// Set this field on `config` from edited text, with the same parsing the
    /// environment value gets.
    fn apply(self, config: &mut Config, raw: &str) {
        match self {
            Field::BaseUrl => config.base_url = raw.trim().to_string(),
            Field::Model => config.model = raw.trim().to_string(),
            Field::ApiKey => config.api_key = raw.trim().to_string(),
            Field::Stream => config.stream = stream_on(raw),
            Field::ContextLimit => config.context_limit = parse_limit(raw),
            Field::UserName => config.user_name = name_or_default(raw, DEFAULT_USER_NAME),
            Field::AgentName => config.agent_name = name_or_default(raw, DEFAULT_AGENT_NAME),
            // Blank is the off state here, so the row trims but never substitutes.
            Field::CharactersDir => config.characters_dir = raw.trim().to_string(),
            Field::Language => config.language = Lang::from_token(raw),
            Field::Portrait => config.portrait = PortraitMode::from_token(raw),
            Field::ConnectTimeout => {
                config.connect_timeout_ms = parse_timeout_ms(raw, DEFAULT_CONNECT_TIMEOUT_MS)
                    .unwrap_or(DEFAULT_CONNECT_TIMEOUT_MS)
            }
            Field::ReadTimeout => {
                config.read_timeout_ms = parse_timeout_ms(raw, DEFAULT_READ_TIMEOUT_MS)
                    .unwrap_or(DEFAULT_READ_TIMEOUT_MS)
            }
            Field::PlainTimeout => {
                config.plain_timeout_ms = parse_timeout_ms(raw, DEFAULT_PLAIN_TIMEOUT_MS)
                    .unwrap_or(DEFAULT_PLAIN_TIMEOUT_MS)
            }
            Field::RetryPolicy => config.retry_policy = RetryPolicy::from_token(raw),
            // Blank is the off state for both paths, so the row trims but never substitutes.
            Field::SessionFile => config.session_file = raw.trim().to_string(),
            Field::ExportFile => config.export_file = raw.trim().to_string(),
        }
    }

    /// Apply one value with the same validation used by startup and F2. Blank values
    /// keep their documented defaults; explicit context `0` remains unlimited.
    fn try_apply(self, config: &mut Config, raw: &str) -> Result<(), ConfigError> {
        let error = || ConfigError::invalid(self, raw);
        match self {
            Field::ContextLimit => {
                let trimmed = raw.trim();
                if trimmed.is_empty() || trimmed == "0" {
                    config.context_limit = None;
                } else {
                    let parsed = trimmed.parse::<usize>().map_err(|_| error())?;
                    config.context_limit = NonZeroUsize::new(parsed);
                }
            }
            Field::Language => {
                config.language = if raw.trim().is_empty() {
                    Lang::Auto
                } else {
                    Lang::parse_token(raw).ok_or_else(error)?
                };
            }
            Field::Portrait => {
                config.portrait = if raw.trim().is_empty() {
                    PortraitMode::Braille
                } else {
                    PortraitMode::parse_token(raw).ok_or_else(error)?
                };
            }
            Field::ConnectTimeout => {
                config.connect_timeout_ms =
                    parse_timeout_ms(raw, DEFAULT_CONNECT_TIMEOUT_MS).ok_or_else(error)?;
            }
            Field::ReadTimeout => {
                config.read_timeout_ms =
                    parse_timeout_ms(raw, DEFAULT_READ_TIMEOUT_MS).ok_or_else(error)?;
            }
            Field::PlainTimeout => {
                config.plain_timeout_ms =
                    parse_timeout_ms(raw, DEFAULT_PLAIN_TIMEOUT_MS).ok_or_else(error)?;
            }
            Field::RetryPolicy => {
                config.retry_policy = if raw.trim().is_empty() {
                    DEFAULT_RETRY_POLICY
                } else {
                    RetryPolicy::parse_token(raw).ok_or_else(error)?
                };
            }
            _ => self.apply(config, raw),
        }
        Ok(())
    }
}

/// The settings in force. The event loop builds the backend from a `Config`, so
/// replacing it is what changes how the next request is made.
#[derive(Clone, PartialEq, Eq)]
pub struct Config {
    /// OpenAI-compatible base URL; blank selects the echo placeholder.
    pub base_url: String,
    /// Model name sent to the endpoint.
    pub model: String,
    /// Bearer token; blank omits the `Authorization` header.
    pub api_key: String,
    /// Stream replies via SSE.
    pub stream: bool,
    /// Token budget for the conversation; `None` means unlimited.
    pub context_limit: Option<NonZeroUsize>,
    /// The label the history shows on the user's turns.
    pub user_name: String,
    /// The label the history shows on the agent's turns while it plays itself; a
    /// character in play replaces it.
    pub agent_name: String,
    /// Directory the F3 screen picks cards from; blank leaves the feature off. This is
    /// the row's text: the event loop checks it against the disk and takes the picker
    /// away when the path is not a directory, without changing what the row holds.
    pub characters_dir: String,
    /// The interface language. `Auto` means the locale read at startup; a stored
    /// `Auto` after that reads as English (US). Changing it commits like any other
    /// row, and the App opens a fresh conversation for it because the words already
    /// on screen belong to the language being left.
    pub language: Lang,
    /// How a card's picture is drawn behind the history. Changing it needs no fresh
    /// conversation and no new request: it is a rendering choice, so the next frame
    /// already uses it.
    pub portrait: PortraitMode,
    /// Connect phase timeout in milliseconds; an unreachable endpoint fails fast.
    pub connect_timeout_ms: u64,
    /// Per-read timeout in milliseconds; a streamed reply may legitimately run far
    /// longer than any total deadline, while a stalled connection still errors out.
    pub read_timeout_ms: u64,
    /// Total deadline in milliseconds for a non-streaming request, whose response head
    /// arrives only once the endpoint has generated the whole completion.
    pub plain_timeout_ms: u64,
    /// Whether a rate-limited or unavailable response is retried once under a bound.
    pub retry_policy: RetryPolicy,
    /// Where the committed conversation is saved between runs; blank leaves the
    /// feature off. The file is written atomically and privately (0600), and a file
    /// this run did not create is never overwritten.
    pub session_file: String,
    /// Where Ctrl-E writes the conversation as Markdown; blank leaves the export off.
    pub export_file: String,
}

/// The settings a run starts with when no `DP_*` variable is set.
impl Default for Config {
    fn default() -> Self {
        Self {
            base_url: DEFAULT_BASE_URL.to_string(),
            model: DEFAULT_MODEL.to_string(),
            api_key: DEFAULT_API_KEY.to_string(),
            stream: DEFAULT_STREAM,
            context_limit: DEFAULT_CONTEXT_LIMIT,
            user_name: DEFAULT_USER_NAME.to_string(),
            agent_name: DEFAULT_AGENT_NAME.to_string(),
            characters_dir: DEFAULT_CHARACTERS_DIR.to_string(),
            language: DEFAULT_LANGUAGE,
            portrait: DEFAULT_PORTRAIT,
            connect_timeout_ms: DEFAULT_CONNECT_TIMEOUT_MS,
            read_timeout_ms: DEFAULT_READ_TIMEOUT_MS,
            plain_timeout_ms: DEFAULT_PLAIN_TIMEOUT_MS,
            retry_policy: DEFAULT_RETRY_POLICY,
            session_file: String::new(),
            export_file: String::new(),
        }
    }
}

impl Config {
    /// Read the settings from the environment: each variable overrides its default
    /// only when it holds something other than blanks. `auto` — including the
    /// language nothing named — is resolved here and only here, so the rest of the
    /// run never reads the locale again.
    pub fn from_env() -> Result<Self, ConfigError> {
        let mut config = Self::default();
        for field in Field::ORDER {
            if let Some(value) = non_empty_env(field.env_key()) {
                field.try_apply(&mut config, &value)?;
            }
        }
        config.language = config.language.resolve(lang::system_locale().as_deref());
        config.validate_paths()?;
        Ok(config)
    }

    /// Whether an OpenAI-compatible endpoint is configured; blank means the echo
    /// placeholder answers instead.
    #[must_use]
    pub fn endpoint_configured(&self) -> bool {
        !self.base_url.trim().is_empty()
    }

    /// The token budget as the rest of the app wants it: `None` is unlimited.
    #[must_use]
    pub fn context_budget(&self) -> Option<usize> {
        self.context_limit.map(NonZeroUsize::get)
    }

    /// The string table this setting speaks. A stored `Auto` resolves with no locale
    /// of its own — only [`Config::from_env`] reads one — so it reads as English.
    #[must_use]
    pub fn texts(&self) -> &'static Texts {
        lang::texts(self.language.resolve(None))
    }

    /// Reject a session/export alias before any output can overwrite the other format.
    pub(crate) fn validate_paths(&self) -> Result<(), ConfigError> {
        if session_export_paths_collide(&self.session_file, &self.export_file) {
            Err(ConfigError::session_export_collision())
        } else {
            Ok(())
        }
    }
}

/// A secret's presence in a debug rendering: set or unset, never its bytes.
fn redacted(secret: &str) -> &'static str {
    if secret.is_empty() {
        "<unset>"
    } else {
        "<redacted>"
    }
}

/// Resolve `path` to an absolute comparison key. Existing components are canonicalized
/// left to right so a symlink is resolved before any following `..` is applied, exactly
/// as the filesystem resolves it; once a component does not exist, the remaining suffix
/// is normalized lexically. This catches aliases through symlinked parents without
/// requiring the output file to exist yet.
fn canonical_with_existing_ancestor(path: &Path) -> PathBuf {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(path)
    };
    let mut resolved = PathBuf::new();
    let mut suffix = Vec::new();
    let mut existing = true;
    for component in absolute.components() {
        match component {
            Component::Prefix(prefix) => resolved.push(prefix.as_os_str()),
            Component::RootDir => resolved.push(component.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                if existing || suffix.pop().is_none() {
                    resolved.pop();
                }
            }
            Component::Normal(part) => {
                if !existing {
                    suffix.push(part.to_os_string());
                    continue;
                }
                let candidate = resolved.join(part);
                if candidate.exists() {
                    resolved = std::fs::canonicalize(&candidate).unwrap_or(candidate);
                } else {
                    existing = false;
                    suffix.push(part.to_os_string());
                }
            }
        }
    }
    for part in suffix {
        resolved.push(part);
    }
    resolved
}

/// Whether two configured output paths name the same file after trimming, resolving
/// existing symlinked components, and lexically normalizing any not-yet-created suffix.
/// Blank paths are independent off states and never collide.
pub(crate) fn session_export_paths_collide(session: &str, export: &str) -> bool {
    let session = session.trim();
    let export = export.trim();
    if session.is_empty() || export.is_empty() {
        return false;
    }
    canonical_with_existing_ancestor(Path::new(session))
        == canonical_with_existing_ancestor(Path::new(export))
}

impl fmt::Debug for Config {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Config")
            .field("base_url", &self.base_url)
            .field("model", &self.model)
            .field("api_key", &redacted(&self.api_key))
            .field("stream", &self.stream)
            .field("context_limit", &self.context_limit)
            .field("user_name", &self.user_name)
            .field("agent_name", &self.agent_name)
            .field("characters_dir", &self.characters_dir)
            .field("language", &self.language)
            .field("portrait", &self.portrait)
            .field("connect_timeout_ms", &self.connect_timeout_ms)
            .field("read_timeout_ms", &self.read_timeout_ms)
            .field("plain_timeout_ms", &self.plain_timeout_ms)
            .field("retry_policy", &self.retry_policy)
            .field("session_file", &self.session_file)
            .field("export_file", &self.export_file)
            .finish()
    }
}

/// Which row the configuration screen's caret moves to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Direction {
    Up,
    Down,
}

/// Clamp a byte offset to the nearest preceding UTF-8 boundary.
pub(crate) fn caret_boundary(text: &str, caret: usize) -> usize {
    let mut caret = caret.min(text.len());
    while !text.is_char_boundary(caret) {
        caret -= 1;
    }
    caret
}

pub(crate) fn previous_char_boundary(text: &str, caret: usize) -> usize {
    let caret = caret_boundary(text, caret);
    text[..caret]
        .char_indices()
        .next_back()
        .map_or(0, |(index, _)| index)
}

pub(crate) fn next_char_boundary(text: &str, caret: usize) -> usize {
    let caret = caret_boundary(text, caret);
    text[caret..]
        .chars()
        .next()
        .map_or(text.len(), |c| caret + c.len_utf8())
}

/// The F2 screen's editing state: one text buffer per field plus which row the
/// caret is on. The live [`Config`] is untouched until [`ConfigScreen::draft`] is
/// committed, so Esc drops the edits.
#[derive(Clone, PartialEq, Eq)]
pub struct ConfigScreen {
    values: [String; Field::ORDER.len()],
    /// Independent byte carets, one per field, so moving between rows does not
    /// discard where each value was being edited.
    carets: [usize; Field::ORDER.len()],
    selected: usize,
    /// Whether the API key still holds the live credential. The first keystroke on
    /// that row replaces it instead of appending to a secret the screen only shows
    /// masked.
    key_fresh: bool,
    /// Whether the "Your name" row is drawn. A `Me` card that carries a name settles
    /// that name, and [`ConfigScreen::hide_name_row`] takes the row out rather than
    /// leaving it editable and inert. The draft holds every value either way, so hiding
    /// a row never writes the card's name into the settings.
    shows_name_row: bool,
    /// The last rejected draft, shown in the popup until the next edit or selection.
    error: Option<ConfigError>,
}

impl fmt::Debug for ConfigScreen {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut values = self.values.clone();
        if let Some(row) = Field::ORDER
            .iter()
            .position(|field| *field == Field::ApiKey)
        {
            let shown = redacted(&values[row]).to_string();
            values[row] = shown;
        }
        f.debug_struct("ConfigScreen")
            .field("values", &values)
            .field("carets", &self.carets)
            .field("selected", &self.selected)
            .field("key_fresh", &self.key_fresh)
            .field("shows_name_row", &self.shows_name_row)
            .field("error", &self.error)
            .finish()
    }
}

impl ConfigScreen {
    /// Start from `config` with the first row selected.
    #[must_use]
    pub fn new(config: &Config) -> Self {
        let values = std::array::from_fn(|index| Field::ORDER[index].text(config));
        let carets = std::array::from_fn(|index| values[index].len());
        Self {
            values,
            carets,
            selected: 0,
            key_fresh: true,
            shows_name_row: true,
            error: None,
        }
    }

    /// Take the "Your name" row off the screen. The name is already settled by a `Me`
    /// card, and a row that can be typed in but whose edit is discarded is worse on
    /// screen than a row that is simply not there. Only what is drawn and where the caret
    /// travels change: [`ConfigScreen::draft`] still applies all ten fields, so the
    /// stored name survives the card that hid the row.
    #[must_use]
    pub fn hide_name_row(mut self) -> Self {
        self.shows_name_row = false;
        let visible = self.visible_fields();
        if !visible.iter().any(|(index, _)| *index == self.selected) {
            self.selected = visible
                .iter()
                .filter(|(index, _)| *index < self.selected)
                .map(|(index, _)| *index)
                .next_back()
                .unwrap_or(0);
        }
        self
    }

    /// The rows the screen draws, as `(field order index, field)`: every field except
    /// "Your name" once [`ConfigScreen::hide_name_row`] has run.
    #[must_use]
    pub fn visible_fields(&self) -> Vec<(usize, Field)> {
        Field::ORDER
            .iter()
            .enumerate()
            .filter(|(_, field)| **field != Field::UserName || self.shows_name_row)
            .map(|(index, field)| (index, *field))
            .collect()
    }

    /// The row the caret occupies on screen: its place among the rows that are drawn,
    /// not its index in `Field::ORDER` — the two part company as soon as a row is
    /// hidden, and a caret left on the ORDER index would point a row below the one it
    /// edits.
    #[must_use]
    #[cfg(test)]
    pub fn caret_row(&self) -> usize {
        self.visible_fields()
            .iter()
            .position(|(index, _)| *index == self.selected)
            .unwrap_or(0)
    }

    /// The settings the edits would produce: text fields trimmed, the stream toggle
    /// and the context limit parsed by the same rules the environment values get.
    #[cfg(test)]
    #[must_use]
    pub fn draft(&self) -> Config {
        let mut config = Config::default();
        for (index, field) in Field::ORDER.iter().enumerate() {
            field.apply(&mut config, &self.values[index]);
        }
        config
    }

    /// Validate the draft before any live state is changed. Invalid context-limit,
    /// language, portrait, timeout, or retry-policy text returns the offending row and
    /// value; all other fields use the same parsing as the environment.
    pub fn try_draft(&self) -> Result<Config, ConfigError> {
        let mut config = Config::default();
        for (index, field) in Field::ORDER.iter().enumerate() {
            field.try_apply(&mut config, &self.values[index])?;
        }
        config.validate_paths()?;
        Ok(config)
    }

    /// Remember a rejected draft and put the caret on the offending row so the popup
    /// shows exactly what needs fixing.
    pub fn set_error(&mut self, error: ConfigError) {
        if let Some(index) = Field::ORDER.iter().position(|field| *field == error.field) {
            self.selected = index;
        }
        self.error = Some(error);
    }

    /// The last rejected draft, if any; [`ConfigScreen::set_error`] sets it and any
    /// next edit or selection clears it.
    #[must_use]
    pub fn error(&self) -> Option<&ConfigError> {
        self.error.as_ref()
    }

    fn clear_error(&mut self) {
        self.error = None;
    }

    /// Index of the row the caret is on.
    #[must_use]
    pub fn selected(&self) -> usize {
        self.selected
    }

    /// A row's editable text, for display.
    #[must_use]
    pub fn value(&self, index: usize) -> &str {
        &self.values[index]
    }

    /// Byte offset of a field's editing caret.
    #[must_use]
    pub fn caret(&self, index: usize) -> usize {
        caret_boundary(&self.values[index], self.carets[index])
    }

    /// Move a typed field's caret one Unicode scalar. Toggle rows ignore this;
    /// their Left/Right behavior is handled by `set_stream` and the cycle methods.
    pub fn move_caret(&mut self, backward: bool) {
        let index = self.selected;
        if !Field::ORDER[index].is_text() {
            return;
        }
        self.clear_error();
        let caret = self.caret(index);
        self.carets[index] = if backward {
            previous_char_boundary(&self.values[index], caret)
        } else {
            next_char_boundary(&self.values[index], caret)
        };
    }

    /// Insert text at the selected field's caret. The caller normalizes pasted
    /// line breaks for this single-line editor; ordinary typing uses `insert_char`.
    pub fn insert_str(&mut self, text: &str) {
        let index = self.selected;
        let field = Field::ORDER[index];
        if text.is_empty() || !field.is_text() {
            return;
        }
        self.clear_error();
        if field == Field::ApiKey && self.key_fresh {
            self.values[index].clear();
            self.carets[index] = 0;
            self.key_fresh = false;
        }
        let caret = self.caret(index);
        self.values[index].insert_str(caret, text);
        self.carets[index] = caret + text.len();
    }

    /// Move the caret one row; the first and last drawn row stop it rather than
    /// wrapping, so the row count is legible from the keyboard alone. A row the screen
    /// does not draw is stepped over, so the caret never lands on a field it cannot show.
    pub fn move_selection(&mut self, direction: Direction) {
        self.clear_error();
        let rows: Vec<usize> = self
            .visible_fields()
            .into_iter()
            .map(|(index, _)| index)
            .collect();
        let position = rows
            .iter()
            .position(|index| *index == self.selected)
            .unwrap_or(0);
        let next = match direction {
            Direction::Up => position.saturating_sub(1),
            Direction::Down => (position + 1).min(rows.len() - 1),
        };
        self.selected = rows[next];
    }

    /// Insert one character at the selected row's caret; the stream toggle ignores
    /// keystrokes. Typing on the API key row replaces the stored secret rather than
    /// extending it.
    pub fn insert_char(&mut self, c: char) {
        let mut encoded = [0; 4];
        self.insert_str(c.encode_utf8(&mut encoded));
    }

    /// Delete the character before the selected text row's caret.
    pub fn backspace(&mut self) {
        let index = self.selected;
        let field = Field::ORDER[index];
        if !field.is_text() {
            return;
        }
        self.clear_error();
        if field == Field::ApiKey {
            self.key_fresh = false;
        }
        let caret = self.caret(index);
        let start = previous_char_boundary(&self.values[index], caret);
        if start != caret {
            self.values[index].replace_range(start..caret, "");
            self.carets[index] = start;
        }
    }

    /// Turn streaming on or off; other rows ignore it.
    pub fn set_stream(&mut self, on: bool) {
        if Field::ORDER[self.selected] == Field::Stream {
            self.clear_error();
            self.values[self.selected] = stream_text(on).to_string();
            self.carets[self.selected] = self.values[self.selected].len();
        }
    }

    /// Step the language row one way or the other through [`Lang::ORDER`]; other
    /// rows ignore it, the same way the arrows ignore their way on the stream row.
    pub fn cycle_language(&mut self, backward: bool) {
        if Field::ORDER[self.selected] != Field::Language {
            return;
        }
        self.clear_error();
        let current = Lang::from_token(&self.values[self.selected]);
        let stepped = if backward {
            current.previous()
        } else {
            current.next()
        };
        self.values[self.selected] = stepped.token().to_string();
        self.carets[self.selected] = self.values[self.selected].len();
    }

    /// Step the portrait row one way or the other through [`PortraitMode::ORDER`];
    /// other rows ignore it, like the language row does.
    pub fn cycle_portrait(&mut self, backward: bool) {
        if Field::ORDER[self.selected] != Field::Portrait {
            return;
        }
        self.clear_error();
        let current = PortraitMode::from_token(&self.values[self.selected]);
        let stepped = if backward {
            current.previous()
        } else {
            current.next()
        };
        self.values[self.selected] = stepped.token().to_string();
        self.carets[self.selected] = self.values[self.selected].len();
    }

    /// Step the retry policy row one way or the other through [`RetryPolicy::ORDER`];
    /// other rows ignore it, like the language and portrait rows do.
    pub fn cycle_retry(&mut self, backward: bool) {
        if Field::ORDER[self.selected] != Field::RetryPolicy {
            return;
        }
        self.clear_error();
        let current = RetryPolicy::from_token(&self.values[self.selected]);
        let stepped = if backward {
            current.previous()
        } else {
            current.next()
        };
        self.values[self.selected] = stepped.token().to_string();
        self.carets[self.selected] = self.values[self.selected].len();
    }
}

/// One-line notice the chat shows after a configuration change: the settings now in
/// force, both actor labels, the interface language and the portrait rendering
/// included, in the language now in force. The API key is reported as set or unset
/// only, so the credential never lands in the history.
#[must_use]
pub fn summary(config: &Config, texts: &Texts) -> String {
    let budget = match config.context_budget() {
        Some(limit) => limit.to_string(),
        None => texts.summary_unlimited.to_string(),
    };
    // The sixteen values, in the order the template's comment in `lang.rs` fixes.
    let base = if config.base_url.is_empty() {
        texts.summary_none_echo
    } else {
        config.base_url.as_str()
    };
    let model = if config.model.is_empty() {
        texts.summary_none
    } else {
        config.model.as_str()
    };
    let chars = if config.characters_dir.is_empty() {
        texts.summary_off
    } else {
        config.characters_dir.as_str()
    };
    let key = if config.api_key.is_empty() {
        texts.summary_key_unset
    } else {
        texts.summary_key_set
    };
    let session = if config.session_file.is_empty() {
        texts.summary_path_none
    } else {
        texts.summary_path_set
    };
    let export = if config.export_file.is_empty() {
        texts.summary_path_none
    } else {
        texts.summary_path_set
    };
    let values: [&dyn std::fmt::Display; 16] = [
        &base,
        &model,
        &stream_text(config.stream),
        &budget,
        &config.user_name,
        &config.agent_name,
        &chars,
        &config.language.token(),
        &config.portrait.token(),
        &key,
        &config.connect_timeout_ms,
        &config.read_timeout_ms,
        &config.plain_timeout_ms,
        &config.retry_policy.token(),
        &session,
        &export,
    ];
    lang::fill(texts.summary_template, &values)
}

/// How the stream toggle reads on screen and in its editable text.
#[must_use]
fn stream_text(on: bool) -> &'static str {
    if on { "on" } else { "off" }
}

/// Whether a stream value turns streaming on. On unless it reads as one of the
/// off-words, which is how `DP_STREAM` behaved before the screen existed.
#[must_use]
fn stream_on(raw: &str) -> bool {
    !matches!(
        raw.trim().to_lowercase().as_str(),
        "0" | "false" | "off" | "no"
    )
}

/// A context limit in edited text: the positive token count it parses as, or `None`
/// — which means unlimited — when it parses as nothing at all. Same rule as
/// `DP_CONTEXT_LIMIT`, whose `0` reads as unlimited too.
#[must_use]
fn parse_limit(raw: &str) -> Option<NonZeroUsize> {
    raw.trim().parse::<usize>().ok().and_then(NonZeroUsize::new)
}

/// A timeout in edited text: blank keeps `default`, and anything else must be a
/// positive decimal number of milliseconds in `1..=MAX_TIMEOUT_MS`. Zero, negative,
/// non-numeric, and over-range values parse as nothing and are rejected by the caller.
#[must_use]
fn parse_timeout_ms(raw: &str, default: u64) -> Option<u64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Some(default);
    }
    let parsed = trimmed.parse::<u64>().ok()?;
    if parsed == 0 || parsed > MAX_TIMEOUT_MS {
        return None;
    }
    Some(parsed)
}

/// An actor name in edited text: `default` whenever the row holds nothing but blanks,
/// which is how the environment variable behaves too. A blank name would otherwise
/// leave a turn's author with an empty label line.
#[must_use]
fn name_or_default(raw: &str, default: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return default.to_string();
    }
    trimmed.to_string()
}

/// Read an environment variable, treating blank as unset.
fn non_empty_env(key: &str) -> Option<String> {
    std::env::var(key)
        .ok()
        .filter(|value| !value.trim().is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row_of(field: Field) -> usize {
        Field::ORDER
            .iter()
            .position(|candidate| *candidate == field)
            .expect("field is in the screen order")
    }

    /// Walk the caret to a field's row.
    fn walk_to(screen: &mut ConfigScreen, field: Field) {
        for _ in 0..row_of(field) {
            screen.move_selection(Direction::Down);
        }
    }

    #[test]
    fn unset_variables_leave_the_documented_defaults() {
        let config = Config::default();
        assert_eq!(config.base_url, "http://localhost:9931/v1");
        assert_eq!(config.model, "Local");
        assert_eq!(config.api_key, "");
        assert!(config.stream);
        assert_eq!(config.context_limit, None);
        assert_eq!(config.context_budget(), None);
        assert_eq!(config.user_name, "You");
        assert_eq!(config.agent_name, "Persona");
        assert_eq!(config.characters_dir, "");
        assert_eq!(config.language, Lang::Auto);
        assert_eq!(config.portrait, PortraitMode::Braille);
    }

    #[test]
    fn every_field_names_the_variable_that_seeds_it() {
        let keys: Vec<&str> = Field::ORDER.iter().map(|field| field.env_key()).collect();
        assert_eq!(
            keys,
            vec![
                "DP_BASE_URL",
                "DP_MODEL",
                "DP_API_KEY",
                "DP_STREAM",
                "DP_CONTEXT_LIMIT",
                "DP_USER_NAME",
                "DP_AGENT_NAME",
                "DP_CHARACTERS_DIR",
                "DP_LANG",
                "DP_PORTRAIT",
                "DP_CONNECT_TIMEOUT_MS",
                "DP_READ_TIMEOUT_MS",
                "DP_PLAIN_TIMEOUT_MS",
                "DP_RETRY_POLICY",
                "DP_SESSION_FILE",
                "DP_EXPORT_FILE"
            ]
        );
    }

    #[test]
    fn every_setting_has_a_row_that_edits_it_and_only_it() {
        // Destructured field by field, with no `..`: a new `Config` setting stops
        // this compiling until the row that edits it joins the table below, which is
        // what keeps the F2 screen from silently skipping a setting.
        let Config {
            base_url: _,
            model: _,
            api_key: _,
            stream: _,
            context_limit: _,
            user_name: _,
            agent_name: _,
            characters_dir: _,
            language: _,
            portrait: _,
            connect_timeout_ms: _,
            read_timeout_ms: _,
            plain_timeout_ms: _,
            retry_policy: _,
            session_file: _,
            export_file: _,
        } = Config::default();

        let table: [(Field, &str, &str); 16] = [
            (Field::BaseUrl, "http://other/v1", "http://other/v1"),
            (Field::Model, "qwen3", "qwen3"),
            (Field::ApiKey, "sk-new", "sk-new"),
            (Field::Stream, "off", "off"),
            (Field::ContextLimit, "4096", "4096"),
            (Field::UserName, "Efren", "Efren"),
            (Field::AgentName, "Aria", "Aria"),
            (Field::CharactersDir, "cards/aria", "cards/aria"),
            (Field::Language, "es-MX", "es-MX"),
            (Field::Portrait, "blocks", "blocks"),
            (Field::ConnectTimeout, "2500", "2500"),
            (Field::ReadTimeout, "3500", "3500"),
            (Field::PlainTimeout, "4500", "4500"),
            (Field::RetryPolicy, "bounded", "bounded"),
            (Field::SessionFile, "s.json", "s.json"),
            (Field::ExportFile, "e.md", "e.md"),
        ];
        assert_eq!(
            table.len(),
            Field::ORDER.len(),
            "one row on the screen per setting"
        );

        for (field, raw, edited) in table {
            let mut applied = Config::default();
            field.apply(&mut applied, raw);
            assert_eq!(
                field.text(&applied),
                edited,
                "the {field:?} row edits its own setting"
            );

            let mut others = Config::default();
            for other in Field::ORDER {
                if other != field {
                    other.apply(&mut others, raw);
                }
            }
            assert_eq!(
                field.text(&others),
                field.text(&Config::default()),
                "no other row edits the {field:?} setting"
            );
        }
    }

    #[test]
    fn a_blank_base_url_means_the_echo_placeholder() {
        let mut config = Config::default();
        assert!(config.endpoint_configured());
        Field::BaseUrl.apply(&mut config, "   ");
        assert!(!config.endpoint_configured());
    }

    #[test]
    fn a_blank_name_row_keeps_the_documented_default() {
        let mut config = Config::default();
        Field::UserName.apply(&mut config, " Efren ");
        Field::AgentName.apply(&mut config, "Aria");
        assert_eq!(config.user_name, "Efren");
        assert_eq!(config.agent_name, "Aria");

        Field::UserName.apply(&mut config, "   ");
        Field::AgentName.apply(&mut config, "");
        assert_eq!(
            config.user_name, DEFAULT_USER_NAME,
            "a cleared row is not an empty label"
        );
        assert_eq!(config.agent_name, DEFAULT_AGENT_NAME);
    }

    #[test]
    fn a_cleared_characters_row_leaves_the_picker_off() {
        let mut config = Config::default();
        Field::CharactersDir.apply(&mut config, " cards/aria ");
        assert_eq!(config.characters_dir, "cards/aria");

        Field::CharactersDir.apply(&mut config, "   ");
        assert_eq!(
            config.characters_dir, DEFAULT_CHARACTERS_DIR,
            "unlike a name row, a cleared directory row is the off state, not a fallback"
        );
    }

    #[test]
    fn stream_text_parses_only_the_off_words() {
        for off in ["0", "false", "off", "no", " OFF "] {
            assert!(!stream_on(off), "{off} must read as off");
        }
        for on in ["on", "1", "true", "yes", ""] {
            assert!(stream_on(on), "{on} must read as on");
        }
    }

    #[test]
    fn context_limit_parses_like_the_environment_variable() {
        assert_eq!(parse_limit(" 12000 "), NonZeroUsize::new(12000));
        assert_eq!(parse_limit("0"), None);
        assert_eq!(parse_limit("abc"), None);
        assert_eq!(parse_limit("-5"), None);
    }

    #[test]
    fn hiding_the_name_row_draws_one_row_less_and_keeps_the_tenth_value() {
        let config = Config {
            user_name: "Efren".to_string(),
            ..Config::default()
        };
        let shown = ConfigScreen::new(&config);
        let hidden = ConfigScreen::new(&config).hide_name_row();

        assert_eq!(shown.visible_fields().len(), Field::ORDER.len());
        assert_eq!(hidden.visible_fields().len(), Field::ORDER.len() - 1);
        assert!(
            !hidden
                .visible_fields()
                .iter()
                .any(|(_, field)| *field == Field::UserName),
            "the hidden row is not drawn"
        );
        assert_eq!(
            hidden.draft().user_name,
            "Efren",
            "the draft still carries the name the row hid, so a commit cannot overwrite it"
        );
    }

    #[test]
    fn the_caret_steps_over_a_hidden_row_and_stops_at_the_last_one_drawn() {
        let mut screen = ConfigScreen::new(&Config::default()).hide_name_row();

        for _ in 0..Field::ORDER.len() {
            screen.move_selection(Direction::Down);
            assert_ne!(
                Field::ORDER[screen.selected()],
                Field::UserName,
                "the caret never rests on a row the screen does not draw"
            );
        }
        assert_eq!(
            Field::ORDER[screen.selected()],
            Field::ORDER[Field::ORDER.len() - 1],
            "the last drawn row stops the caret rather than wrapping"
        );
        assert_eq!(
            screen.caret_row(),
            screen.visible_fields().len() - 1,
            "the caret's row counts only the rows that are drawn"
        );
    }

    #[test]
    fn screen_starts_with_the_live_config_and_round_trips_it() {
        let config = Config {
            base_url: "http://localhost:11434/v1".to_string(),
            model: "qwen3".to_string(),
            api_key: "sk-test".to_string(),
            stream: false,
            context_limit: NonZeroUsize::new(8000),
            user_name: "Efren".to_string(),
            agent_name: "Aria".to_string(),
            characters_dir: "cards/aria".to_string(),
            language: Lang::EsMx,
            portrait: PortraitMode::Blocks,
            ..Config::default()
        };
        assert_eq!(ConfigScreen::new(&config).draft(), config);
    }

    #[test]
    fn screen_shows_the_toggle_as_on_or_off_and_the_budget_as_a_number() {
        let config = Config {
            stream: false,
            context_limit: NonZeroUsize::new(8000),
            ..Config::default()
        };
        let screen = ConfigScreen::new(&config);
        let stream_row = row_of(Field::Stream);
        let limit_row = row_of(Field::ContextLimit);
        assert_eq!(screen.value(stream_row), "off");
        assert_eq!(screen.value(limit_row), "8000");

        let unlimited = ConfigScreen::new(&Config::default());
        assert_eq!(
            unlimited.value(limit_row),
            "0",
            "an unlimited budget edits as 0"
        );
    }

    #[test]
    fn move_selection_stops_at_the_first_and_last_row() {
        let mut screen = ConfigScreen::new(&Config::default());
        assert_eq!(screen.selected(), 0);
        screen.move_selection(Direction::Up);
        assert_eq!(screen.selected(), 0);
        for _ in 0..Field::ORDER.len() {
            screen.move_selection(Direction::Down);
        }
        assert_eq!(
            screen.selected(),
            Field::ORDER.len() - 1,
            "the caret stops on the last field's row"
        );
        screen.move_selection(Direction::Down);
        assert_eq!(screen.selected(), Field::ORDER.len() - 1);
    }

    #[test]
    fn edits_land_on_the_selected_row_only() {
        let mut screen = ConfigScreen::new(&Config::default());
        for _ in 0..DEFAULT_BASE_URL.len() {
            screen.backspace();
        }
        screen.insert_char('h');
        screen.insert_char('i');

        let draft = screen.draft();
        assert_eq!(draft.base_url, "hi");
        assert_eq!(draft.model, DEFAULT_MODEL);
    }

    #[test]
    fn long_config_values_scroll_with_caret() {
        let config = Config {
            base_url: "http://example.test/v1".to_string(),
            api_key: "sk-old".to_string(),
            ..Config::default()
        };
        let mut screen = ConfigScreen::new(&config);
        let original = screen.value(0).to_string();
        for _ in 0..3 {
            screen.move_caret(true);
        }
        let caret = screen.caret(0);
        assert_eq!(caret, original.len() - 3);
        screen.insert_char('X');
        assert_eq!(
            screen.value(0),
            format!("{}X{}", &original[..caret], &original[caret..])
        );
        screen.backspace();
        assert_eq!(screen.value(0), original);

        screen.move_selection(Direction::Down);
        let model = screen.value(1).to_string();
        screen.move_caret(true);
        screen.insert_char('Y');
        assert_eq!(
            screen.value(1),
            format!(
                "{}Y{}",
                &model[..model.len() - 1],
                &model[model.len() - 1..]
            )
        );
        screen.move_selection(Direction::Up);
        assert_eq!(screen.caret(0), caret, "each field keeps its own caret");

        let mut toggles = ConfigScreen::new(&config);
        walk_to(&mut toggles, Field::Stream);
        let stream = toggles.value(toggles.selected()).to_string();
        toggles.move_caret(true);
        assert_eq!(toggles.value(toggles.selected()), stream);
        toggles.set_stream(!toggles.value(toggles.selected()).eq("on"));
        assert_ne!(toggles.value(toggles.selected()), stream);

        let mut secret = ConfigScreen::new(&config);
        walk_to(&mut secret, Field::ApiKey);
        secret.insert_char('n');
        assert_eq!(secret.value(secret.selected()), "n");
        secret.move_caret(true);
        secret.insert_char('m');
        assert_eq!(secret.value(secret.selected()), "mn");
    }

    #[test]
    fn typing_on_the_api_key_row_replaces_the_stored_secret() {
        let config = Config {
            api_key: "sk-old".to_string(),
            ..Config::default()
        };
        let mut screen = ConfigScreen::new(&config);
        for _ in 0..row_of(Field::ApiKey) {
            screen.move_selection(Direction::Down);
        }

        screen.insert_char('n');

        assert_eq!(screen.draft().api_key, "n");
        assert_eq!(screen.value(row_of(Field::ApiKey)), "n");
    }

    #[test]
    fn backspace_edits_a_fresh_secret_instead_of_replacing_it() {
        let config = Config {
            api_key: "sk-old".to_string(),
            ..Config::default()
        };
        let mut screen = ConfigScreen::new(&config);
        for _ in 0..row_of(Field::ApiKey) {
            screen.move_selection(Direction::Down);
        }

        screen.backspace();
        assert_eq!(screen.draft().api_key, "sk-ol");

        screen.insert_char('d');
        assert_eq!(screen.draft().api_key, "sk-old");
    }

    #[test]
    fn the_stream_row_toggles_but_ignores_typing() {
        let mut screen = ConfigScreen::new(&Config::default());
        for _ in 0..row_of(Field::Stream) {
            screen.move_selection(Direction::Down);
        }
        assert_eq!(screen.selected(), row_of(Field::Stream));
        screen.insert_char('x');
        screen.backspace();
        assert_eq!(screen.draft().stream, DEFAULT_STREAM);

        screen.set_stream(false);
        assert!(!screen.draft().stream);
        screen.set_stream(true);
        assert!(screen.draft().stream);
    }

    #[test]
    fn set_stream_leaves_other_rows_alone() {
        let mut screen = ConfigScreen::new(&Config::default());
        screen.set_stream(false);
        assert!(
            screen.draft().stream,
            "row 0 is the base URL, not the toggle"
        );
    }

    #[test]
    fn the_language_row_cycles_but_ignores_typing() {
        let mut screen = ConfigScreen::new(&Config::default());
        walk_to(&mut screen, Field::Language);
        assert_eq!(screen.selected(), row_of(Field::Language));
        screen.insert_char('x');
        screen.backspace();
        assert_eq!(screen.draft().language, DEFAULT_LANGUAGE);

        screen.cycle_language(false);
        assert_eq!(screen.draft().language, Lang::EnUs);
        screen.cycle_language(false);
        assert_eq!(screen.draft().language, Lang::EsMx);
        screen.cycle_language(false);
        assert_eq!(
            screen.draft().language,
            Lang::Auto,
            "the row wraps at the end"
        );
        screen.cycle_language(true);
        assert_eq!(screen.draft().language, Lang::EsMx, "and wraps back");
    }

    #[test]
    fn cycle_language_leaves_other_rows_alone() {
        let mut screen = ConfigScreen::new(&Config::default());
        screen.cycle_language(false);
        assert_eq!(
            screen.draft().language,
            DEFAULT_LANGUAGE,
            "row 0 is the base URL, not the language row"
        );
    }

    #[test]
    fn portrait_tokens_round_trip_through_parsing() {
        for mode in PortraitMode::ORDER {
            assert_eq!(PortraitMode::from_token(mode.token()), mode);
        }
        assert_eq!(PortraitMode::from_token(" Blocks "), PortraitMode::Blocks);
        assert_eq!(PortraitMode::from_token("none"), PortraitMode::Off);
        assert_eq!(
            PortraitMode::from_token("brail"),
            PortraitMode::Braille,
            "a typo lands on the default"
        );
        assert_eq!(
            PortraitMode::from_token(""),
            DEFAULT_PORTRAIT,
            "and so does a blank, so no variable mistake takes the picture away",
        );
    }

    #[test]
    fn the_portrait_row_cycles_but_ignores_typing() {
        let mut screen = ConfigScreen::new(&Config::default());
        walk_to(&mut screen, Field::Portrait);
        assert_eq!(screen.selected(), row_of(Field::Portrait));
        screen.insert_char('x');
        screen.backspace();
        assert_eq!(screen.draft().portrait, DEFAULT_PORTRAIT);

        screen.cycle_portrait(false);
        assert_eq!(screen.draft().portrait, PortraitMode::Blocks);
        screen.cycle_portrait(false);
        assert_eq!(screen.draft().portrait, PortraitMode::Off);
        screen.cycle_portrait(false);
        assert_eq!(
            screen.draft().portrait,
            PortraitMode::Braille,
            "the row wraps at the end"
        );
        screen.cycle_portrait(true);
        assert_eq!(screen.draft().portrait, PortraitMode::Off, "and wraps back");
    }

    #[test]
    fn cycle_portrait_leaves_other_rows_alone() {
        let mut screen = ConfigScreen::new(&Config::default());
        screen.cycle_portrait(false);
        assert_eq!(
            screen.draft().portrait,
            DEFAULT_PORTRAIT,
            "row 0 is the base URL, not the portrait row"
        );
    }

    #[test]
    fn invalid_values_are_rejected_without_disabling_safety() {
        let mut config = Config {
            context_limit: NonZeroUsize::new(1234),
            language: Lang::EsMx,
            portrait: PortraitMode::Off,
            ..Config::default()
        };

        for raw in ["abc", "-5", "1.5"] {
            let before = config.clone();
            let error = Field::ContextLimit
                .try_apply(&mut config, raw)
                .expect_err("an invalid context limit must not become unlimited");
            assert_eq!(error.field, Field::ContextLimit);
            assert_eq!(error.value, raw);
            assert_eq!(config, before, "a rejected value leaves the config intact");
        }

        Field::ContextLimit
            .try_apply(&mut config, "   ")
            .expect("blank keeps the default unlimited setting");
        assert_eq!(config.context_limit, None);
        Field::ContextLimit
            .try_apply(&mut config, "0")
            .expect("zero explicitly means unlimited");
        assert_eq!(config.context_limit, None);
        Field::ContextLimit
            .try_apply(&mut config, "4096")
            .expect("a positive limit remains valid");
        assert_eq!(config.context_limit, NonZeroUsize::new(4096));

        for (field, raw) in [(Field::Language, "klingon"), (Field::Portrait, "brail")] {
            let before = config.clone();
            let error = field
                .try_apply(&mut config, raw)
                .expect_err("an unknown token must not silently select a default");
            assert_eq!(error.field, field);
            assert_eq!(error.value, raw);
            assert_eq!(config, before);

            let mut screen = ConfigScreen::new(&Config::default());
            screen.values[row_of(field)] = raw.to_string();
            assert_eq!(
                screen.try_draft().expect_err("the draft is invalid").field,
                field,
                "the commit path uses the same validator"
            );
        }

        Field::Language
            .try_apply(&mut config, " ")
            .expect("blank language keeps the startup default");
        assert_eq!(config.language, Lang::Auto);
        Field::Portrait
            .try_apply(&mut config, " ")
            .expect("blank portrait keeps the documented default");
        assert_eq!(config.portrait, PortraitMode::Braille);
        Field::Language
            .try_apply(&mut config, "es_MX")
            .expect("the existing locale spelling remains valid");
        assert_eq!(config.language, Lang::EsMx);
        Field::Portrait
            .try_apply(&mut config, "none")
            .expect("the portrait alias remains valid");
        assert_eq!(config.portrait, PortraitMode::Off);

        let error = ConfigError {
            field: Field::ContextLimit,
            value: "abc".to_string(),
            kind: ConfigErrorKind::InvalidValue,
        };
        let english = error.message(lang::texts(Lang::EnUs));
        let spanish = error.message(lang::texts(Lang::EsMx));
        assert!(english.contains("Context limit") && english.contains("abc"));
        assert!(spanish.contains("no válido") && spanish.contains("abc"));
    }

    #[test]
    fn session_export_path_collision() {
        struct Cleanup(std::path::PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        let dir =
            std::env::temp_dir().join(format!("d-persona-path-collision-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("the path fixture is created");
        let _cleanup = Cleanup(dir.clone());
        let real = dir.join("real");
        std::fs::create_dir(&real).expect("the real parent is created");

        let normalized = Config {
            session_file: dir
                .join("missing/../conversation.json")
                .to_string_lossy()
                .into_owned(),
            export_file: dir.join("conversation.json").to_string_lossy().into_owned(),
            ..Config::default()
        };
        let error = normalized
            .validate_paths()
            .expect_err("a normalized alias is rejected at startup validation");
        assert_eq!(error.kind, ConfigErrorKind::SessionExportCollision);
        assert_eq!(
            error.message(&lang::EN_US),
            "session and export paths must differ"
        );
        assert_ne!(error.message(&lang::EN_US), error.message(&lang::ES_MX));
        let screen = ConfigScreen::new(&normalized);
        assert!(
            screen.try_draft().is_err(),
            "the F2 draft uses the same cross-field validation"
        );

        #[cfg(unix)]
        {
            let link = dir.join("link");
            std::os::unix::fs::symlink(&real, &link).expect("the parent symlink is created");
            let aliased = Config {
                session_file: link
                    .join("conversation.json")
                    .to_string_lossy()
                    .into_owned(),
                export_file: real
                    .join("conversation.json")
                    .to_string_lossy()
                    .into_owned(),
                ..Config::default()
            };
            assert!(
                aliased.validate_paths().is_err(),
                "a symlinked parent cannot alias the export target"
            );

            let sub = real.join("sub");
            std::fs::create_dir(&sub).expect("the symlink target subdirectory is created");
            let deep = dir.join("deep");
            std::os::unix::fs::symlink(&sub, &deep).expect("the nested symlink is created");
            let through_dotdot = Config {
                session_file: deep
                    .join("../conversation.json")
                    .to_string_lossy()
                    .into_owned(),
                export_file: real
                    .join("conversation.json")
                    .to_string_lossy()
                    .into_owned(),
                ..Config::default()
            };
            assert!(
                through_dotdot.validate_paths().is_err(),
                ".. after a symlinked parent resolves through the link target"
            );
        }
    }

    #[test]
    fn debug_output_redacts_the_credential() {
        let config = Config {
            api_key: "sk-secret-token".to_string(),
            ..Config::default()
        };

        let rendered = format!("{config:?}");
        assert!(!rendered.contains("sk-secret-token"), "{rendered}");
        assert!(rendered.contains("<redacted>"), "{rendered}");

        let screen = ConfigScreen::new(&config);
        let rendered = format!("{screen:?}");
        assert!(!rendered.contains("sk-secret-token"), "{rendered}");
        assert!(rendered.contains("<redacted>"), "{rendered}");
    }

    #[test]
    fn config_screen_debug_reports_every_field_and_never_the_key() {
        let config = Config {
            api_key: "sk-debug-secret".to_string(),
            ..Config::default()
        };
        let rendered = format!("{:?}", ConfigScreen::new(&config));
        for field in [
            "values",
            "carets",
            "selected",
            "key_fresh",
            "shows_name_row",
            "error",
        ] {
            assert!(
                rendered.contains(field),
                "Debug output omits {field}: {rendered}"
            );
        }
        assert!(rendered.contains("shows_name_row: true"), "{rendered}");
        assert!(!rendered.contains("sk-debug-secret"), "{rendered}");
        assert!(rendered.contains("<redacted>"), "{rendered}");

        let hidden = format!("{:?}", ConfigScreen::new(&config).hide_name_row());
        assert!(hidden.contains("shows_name_row: false"), "{hidden}");
        assert!(!hidden.contains("sk-debug-secret"), "{hidden}");
    }

    #[test]
    fn summary_reports_the_values_without_the_credential() {
        let config = Config {
            base_url: "http://localhost:11434/v1".to_string(),
            model: "qwen3".to_string(),
            api_key: "sk-secret-token".to_string(),
            stream: false,
            context_limit: NonZeroUsize::new(8000),
            user_name: "Efren".to_string(),
            agent_name: "Aria".to_string(),
            characters_dir: "cards/aria".to_string(),
            language: Lang::EnUs,
            portrait: PortraitMode::Off,
            ..Config::default()
        };
        let note = summary(&config, lang::texts(config.language));

        assert!(note.contains("http://localhost:11434/v1"));
        assert!(note.contains("qwen3"));
        assert!(note.contains("8000"));
        assert!(
            note.contains("you Efren"),
            "the names the history now shows: {note}"
        );
        assert!(
            note.contains("agent Aria"),
            "the agent's own label too: {note}"
        );
        assert!(
            note.contains("chars cards/aria"),
            "the directory the F3 screen now picks from: {note}"
        );
        assert!(
            note.contains("language en-US"),
            "the language the words around it belong to: {note}"
        );
        assert!(
            note.contains("portrait off"),
            "the rendering the picture now gets: {note}"
        );
        assert!(
            !note.contains("sk-secret-token"),
            "the key must stay out of the history"
        );
    }

    #[test]
    fn summary_marks_an_unset_key_and_an_unlimited_budget() {
        let note = summary(&Config::default(), &lang::EN_US);

        assert!(note.contains("key unset"));
        assert!(note.contains("unlimited"));
        assert!(note.contains("chars (off)"), "no directory: {note}");
        assert!(
            note.contains("portrait braille"),
            "a fresh run draws braille dots: {note}"
        );
        assert!(note.contains("session none"), "no session file yet: {note}");
        assert!(note.contains("export none"), "no export path yet: {note}");
    }

    /// GAP-17: the three timeout rows and the retry policy row validate the same way
    /// whether they arrive from the environment or the F2 screen — a positive number of
    /// milliseconds up to the cap, blank keeps the default, and an off/bounded token or
    /// nothing else is accepted; anything else is a `ConfigError` naming the field.
    #[test]
    fn timeout_and_retry_settings_validate() {
        // A timeout is a positive decimal number of milliseconds in 1..=MAX_TIMEOUT_MS;
        // blank keeps the default, and zero, an over-cap value, and non-numbers fail.
        assert_eq!(
            parse_timeout_ms("", DEFAULT_CONNECT_TIMEOUT_MS),
            Some(DEFAULT_CONNECT_TIMEOUT_MS)
        );
        assert_eq!(
            parse_timeout_ms("2500", DEFAULT_CONNECT_TIMEOUT_MS),
            Some(2500)
        );
        assert_eq!(
            parse_timeout_ms("86400000", DEFAULT_CONNECT_TIMEOUT_MS),
            Some(MAX_TIMEOUT_MS)
        );
        assert_eq!(parse_timeout_ms("0", DEFAULT_CONNECT_TIMEOUT_MS), None);
        assert_eq!(
            parse_timeout_ms("86400001", DEFAULT_CONNECT_TIMEOUT_MS),
            None
        );
        assert_eq!(parse_timeout_ms("soon", DEFAULT_CONNECT_TIMEOUT_MS), None);

        // The retry policy reads off/bounded, keeps the default on blank, and rejects
        // anything else.
        assert_eq!(RetryPolicy::parse_token(""), Some(RetryPolicy::Off));
        assert_eq!(RetryPolicy::parse_token("off"), Some(RetryPolicy::Off));
        assert_eq!(
            RetryPolicy::parse_token("bounded"),
            Some(RetryPolicy::Bounded)
        );
        assert_eq!(RetryPolicy::parse_token("sometimes"), None);

        // Applying through the field validates the same way: a good value lands on the
        // config, and a bad one is a ConfigError naming the field.
        let mut config = Config::default();
        assert_eq!(config.connect_timeout_ms, DEFAULT_CONNECT_TIMEOUT_MS);
        assert_eq!(config.retry_policy, RetryPolicy::Off);
        Field::ConnectTimeout
            .try_apply(&mut config, "2500")
            .expect("a valid timeout applies");
        assert_eq!(config.connect_timeout_ms, 2500);
        let err = Field::ReadTimeout
            .try_apply(&mut config, "0")
            .expect_err("zero is not a timeout");
        assert_eq!(err.field, Field::ReadTimeout);
        Field::RetryPolicy
            .try_apply(&mut config, "bounded")
            .expect("a valid policy applies");
        assert_eq!(config.retry_policy, RetryPolicy::Bounded);
        let err = Field::RetryPolicy
            .try_apply(&mut config, "sometimes")
            .expect_err("an unknown policy is rejected");
        assert_eq!(err.field, Field::RetryPolicy);
    }
}
