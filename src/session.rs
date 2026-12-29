//! Opt-in local session persistence and Markdown export (GAP-18).
//!
//! `App` stays I/O-free: every read and write here is driven from the event loop, which
//! owns the configured paths and the committed history. A session file is a small
//! versioned JSON document holding only the committed conversation — each message's
//! role, text, captured actor label, and typed parts when it carried any. It never holds
//! a setting, a persona, or a character; the configured API key is redacted from every
//! captured text field before a write, while other sensitive pasted content is not
//! scrubbed.
//!
//! Writes are atomic and private: a unique temp file in the target's own directory,
//! created mode `0600`, synced, then renamed over the target, so a failure at any step
//! leaves the prior file intact. The parent directory must already exist; nothing here
//! creates directories. Persistence is opt-in — a blank path is off and writes nothing.

use std::fs;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering};

use serde::{Deserialize, Serialize};

use crate::app::{Message, Part, Role};
use crate::lang::Texts;

/// The session file schema version this build reads and writes. There is no migration
/// from any earlier format because none exists: v1 carries actor labels and typed parts
/// from the start.
pub const SESSION_VERSION: u32 = 1;

/// Maximum bytes read from one persisted session before it is rejected.
pub const MAX_SESSION_BYTES: usize = 32 * 1024 * 1024;

/// Bumped per write so two temp files from the same process never collide, even within
/// one clock tick.
static TEMP_NONCE: AtomicU32 = AtomicU32::new(0);

/// Fixed character order for the single-character redaction fallback.
const REDACTION_FALLBACK_ORDER: &str =
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789*#[]-_.:/|!@$%^&()+=?<>~`'{};";

/// Choose a placeholder that cannot itself contain `secret`, so a short or unusual key
/// cannot survive inside the replacement text. A candidate is accepted only when neither
/// its first nor its last character occurs in `secret`: a replacement boundary could
/// otherwise re-form the secret from the character beside the marker. The fallback scans
/// a fixed character order for a single character absent from `secret` (readable ASCII
/// first, then every Unicode scalar), so it cannot appear inside a secret re-formed across
/// either boundary; only a secret holding every Unicode scalar leaves no absent character,
/// where a total return beats panicking while saving a session.
fn redaction_marker(secret: &str) -> String {
    for candidate in ["[redacted]", "[hidden]", "***", "###", "-----"] {
        let boundary_safe = candidate
            .chars()
            .next()
            .zip(candidate.chars().next_back())
            .is_some_and(|(first, last)| !secret.contains(first) && !secret.contains(last));
        if boundary_safe && !candidate.contains(secret) {
            return candidate.to_string();
        }
    }
    if let Some(marker) = REDACTION_FALLBACK_ORDER
        .chars()
        .find(|c| !secret.contains(*c))
    {
        return marker.to_string();
    }
    // The scan covers every Unicode scalar value, a fixed order over all characters.
    // Reaching this arm requires a secret containing every scalar value, where no absent
    // character exists; a total return beats panicking while saving a session.
    (0..=u32::from(char::MAX))
        .filter_map(char::from_u32)
        .find(|c| !secret.contains(*c))
        .map_or_else(|| "*".to_string(), |c| c.to_string())
}

/// The v1 session file: a version tag and the committed messages in order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionFile {
    pub version: u32,
    pub messages: Vec<SessionMessage>,
}

/// One committed message as the session file stores it: the role, the text, the actor
/// label captured at commit time, and the typed parts only when the turn carried any.
/// This is conversation data and nothing else — never a setting, persona, or key.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionMessage {
    pub role: String,
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub parts: Vec<Part>,
}

impl SessionMessage {
    /// Capture a committed message and its commit-time label for the session file.
    #[must_use]
    pub fn capture(message: &Message, label: Option<&str>) -> Self {
        Self::capture_redacted(message, label, "")
    }

    /// Capture a committed message while redacting a configured credential from every
    /// captured text field. The in-memory message is not changed; an empty secret is a
    /// deliberate no-op rather than a replace-everywhere operation.
    #[must_use]
    pub fn capture_redacted(message: &Message, label: Option<&str>, secret: &str) -> Self {
        let mut captured = Self {
            role: role_token(message.role).to_string(),
            content: message.content.clone(),
            label: label.map(str::to_string),
            parts: message.parts.clone(),
        };
        if secret.is_empty() {
            return captured;
        }
        let marker = redaction_marker(secret);
        captured.content = captured.content.replace(secret, &marker);
        captured.label = captured.label.map(|label| label.replace(secret, &marker));
        for part in &mut captured.parts {
            match part {
                Part::Reasoning { text } => *text = text.replace(secret, &marker),
                Part::ToolCall {
                    id,
                    name,
                    arguments,
                } => {
                    *id = id.replace(secret, &marker);
                    *name = name.replace(secret, &marker);
                    *arguments = arguments.replace(secret, &marker);
                }
            }
        }
        captured
    }

    /// Rebuild the app message this stored entry represents. The role is validated, so
    /// a file carrying an unknown role is rejected here rather than surfacing later.
    pub fn restore(&self) -> Result<Message, SessionError> {
        Ok(Message {
            role: role_from_token(&self.role)?,
            content: self.content.clone(),
            parts: self.parts.clone(),
        })
    }
}

/// The wire token for a role, the same vocabulary the session file stores.
#[must_use]
fn role_token(role: Role) -> &'static str {
    match role {
        Role::User => "user",
        Role::Agent => "agent",
        Role::System => "system",
        Role::Summary => "summary",
    }
}

/// The role a stored token names, or [`SessionError::InvalidRole`] for anything else.
fn role_from_token(token: &str) -> Result<Role, SessionError> {
    match token {
        "user" => Ok(Role::User),
        "agent" => Ok(Role::Agent),
        "system" => Ok(Role::System),
        "summary" => Ok(Role::Summary),
        other => Err(SessionError::InvalidRole(other.to_string())),
    }
}

/// Why a session file was rejected or a read/write failed.
#[derive(Debug, thiserror::Error)]
pub enum SessionError {
    /// The file is not the JSON this reads, or a required field is missing.
    #[error("session file is not valid JSON or is missing a required field")]
    Malformed,
    /// The file declares a version this build does not read.
    #[error("session file version {0} is not supported")]
    UnsupportedVersion(u32),
    /// A stored message carries a role this build does not know.
    #[error("session message has an unsupported role: {0}")]
    InvalidRole(String),
    /// The session and export paths resolve to the same file.
    #[error("session and export paths must differ")]
    PathCollision,
    /// The filesystem refused a read or an atomic write.
    #[error("session file I/O failed: {0}")]
    Io(#[from] std::io::Error),
}

/// Load and validate the session file at `path`.
///
/// `Ok(None)` when the path is blank or does not exist — a fresh start that creates the
/// file only on the first saved mutation. `Ok(Some(messages))` when the file is a valid
/// v1 document. `Err` when the file is malformed, declares an unsupported version, or
/// carries an invalid role: the caller leaves such a file untouched, pushes a localized
/// notice, and disables persistence for the rest of the run. Unknown extra fields are
/// ignored, so a file written by a future v1-compatible build still loads.
pub fn load(path: &str) -> Result<Option<Vec<SessionMessage>>, SessionError> {
    let path = path.trim();
    if path.is_empty() {
        return Ok(None);
    }
    let bytes = match crate::file::read_regular(Path::new(path), MAX_SESSION_BYTES) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(SessionError::Io(error)),
    };
    let file: SessionFile = serde_json::from_slice(&bytes).map_err(|_| SessionError::Malformed)?;
    if file.version != SESSION_VERSION {
        return Err(SessionError::UnsupportedVersion(file.version));
    }
    // Validate every role and required captured label up front so a bad entry
    // rejects the whole file rather than surfacing halfway through a restore.
    for message in &file.messages {
        role_from_token(&message.role)?;
        if message
            .label
            .as_deref()
            .is_none_or(|label| label.trim().is_empty())
        {
            return Err(SessionError::Malformed);
        }
    }
    Ok(Some(file.messages))
}

/// Save `messages` to `path` as a v1 session file, atomically and mode `0600`.
///
/// A blank path saves nothing: persistence is opt-in. The document is written to a
/// unique temp file in the target's directory, synced, and renamed over the target, so
/// a failure leaves the prior file intact. The parent directory must already exist.
pub fn save(path: &str, messages: &[SessionMessage]) -> Result<(), SessionError> {
    let path = path.trim();
    if path.is_empty() {
        return Ok(());
    }
    let file = SessionFile {
        version: SESSION_VERSION,
        messages: messages.to_vec(),
    };
    let text = serde_json::to_string_pretty(&file).map_err(std::io::Error::other)?;
    check_session_len(text.len()).map_err(SessionError::Io)?;
    write_atomic(path, text.as_bytes())
}

/// Keep a session write inside the same ceiling its reader enforces, so the app never
/// writes a file it would refuse to load on the next startup.
fn check_session_len(bytes: usize) -> Result<(), std::io::Error> {
    if bytes > MAX_SESSION_BYTES {
        Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("session file exceeds {MAX_SESSION_BYTES} bytes"),
        ))
    } else {
        Ok(())
    }
}

/// Escape an untrusted inline label without allowing a newline or Markdown punctuation
/// to create a new heading or other document structure.
fn escape_inline(text: &str) -> String {
    let normalized = text.replace("\r\n", " ").replace(['\r', '\n'], " ");
    let mut escaped = String::with_capacity(normalized.len());
    for character in normalized.chars() {
        if character.is_control() {
            escaped.push_str(&format!("\\u{{{:x}}}", character as u32));
        } else if character.is_ascii_punctuation() {
            escaped.push('\\');
            escaped.push(character);
        } else {
            escaped.push(character);
        }
    }
    escaped
}

fn longest_backtick_run(text: &str) -> usize {
    let mut longest = 0usize;
    let mut current = 0usize;
    for byte in text.bytes() {
        if byte == b'`' {
            current += 1;
            longest = longest.max(current);
        } else {
            current = 0;
        }
    }
    longest
}

/// Write one untrusted text block behind a fence longer than every backtick run in it.
fn push_fenced(markdown: &mut String, text: &str) {
    let fence = "`".repeat(longest_backtick_run(text).saturating_add(1).max(3));
    markdown.push_str(&fence);
    markdown.push_str("text\n");
    markdown.push_str(text);
    if !text.is_empty() && !text.ends_with('\n') {
        markdown.push('\n');
    }
    markdown.push_str(&fence);
    markdown.push_str("\n\n");
}

/// Export to `export_path` after rejecting an alias with the session output path.
/// The write is atomic and mode `0600`; blank paths retain their off-state behavior.
pub fn export_with_session(
    export_path: &str,
    session_path: &str,
    messages: &[SessionMessage],
    texts: &Texts,
) -> Result<(), SessionError> {
    if crate::config::session_export_paths_collide(session_path, export_path) {
        return Err(SessionError::PathCollision);
    }
    export(export_path, messages, texts)
}

/// Export `messages` as Markdown with escaped inline labels and dynamically sized
/// fences around every untrusted text block. The write is atomic and mode `0600`.
pub fn export(path: &str, messages: &[SessionMessage], texts: &Texts) -> Result<(), SessionError> {
    let path = path.trim();
    if path.is_empty() {
        return Ok(());
    }
    let mut markdown = String::new();
    for message in messages {
        // System notices are UI status text, not conversation; never export them.
        if message.role == "system" {
            continue;
        }
        let label = escape_inline(message.label.as_deref().unwrap_or(texts.export_unlabeled));
        markdown.push_str("## ");
        markdown.push_str(&label);
        markdown.push_str("\n\n");
        if !message.content.trim().is_empty() {
            push_fenced(&mut markdown, message.content.trim_end());
        }
        for part in &message.parts {
            match part {
                Part::Reasoning { text } => {
                    markdown.push_str("### ");
                    markdown.push_str(texts.part_reasoning_label);
                    markdown.push_str("\n\n");
                    push_fenced(&mut markdown, text.trim_end());
                }
                Part::ToolCall {
                    id,
                    name,
                    arguments,
                } => {
                    markdown.push_str("### ");
                    markdown.push_str(texts.part_tool_call_label);
                    markdown.push_str(": ");
                    markdown.push_str(&escape_inline(name));
                    markdown.push_str("\n\n");
                    let tool = format!("id: {id}\n{}", arguments.trim_end());
                    push_fenced(&mut markdown, &tool);
                }
            }
        }
    }
    write_atomic(path, markdown.as_bytes())
}

/// Write `bytes` to `path` atomically: a unique temp file in the same directory,
/// created mode `0600`, synced, then renamed over the target. A failure at any step
/// leaves the prior target intact and removes the temp file. The parent directory must
/// already exist; this never creates one.
fn write_atomic(path: &str, bytes: &[u8]) -> Result<(), SessionError> {
    let target = Path::new(path);
    let directory = target
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let stem = target
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("session");
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|since| since.as_nanos())
        .unwrap_or(0);
    let nonce = TEMP_NONCE.fetch_add(1, Ordering::Relaxed);
    let temp = directory.join(format!(".{stem}.{nanos}.{nonce}.tmp"));

    // Mode 0600 from creation: the conversation is sensitive before it ever lands.
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = match options.open(&temp) {
        Ok(file) => file,
        Err(error) => return Err(SessionError::Io(error)),
    };
    let result = file
        .write_all(bytes)
        .and_then(|_| file.sync_all())
        .and_then(|_| {
            drop(file);
            fs::rename(&temp, target)
        });
    if result.is_err() {
        // Leave no half-written temp behind; the prior target is untouched either way.
        let _ = fs::remove_file(&temp);
    }
    Ok(result?)
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;
    use crate::app::{Message, Part, Role};

    /// A private temp directory unique to this test process, removed on the way out.
    struct TempDir(std::path::PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "d-persona-{tag}-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|since| since.as_nanos())
                    .unwrap_or(0)
            ));
            fs::create_dir_all(&path).expect("the temp directory is created");
            Self(path)
        }

        fn path(&self, name: &str) -> String {
            self.0
                .join(name)
                .to_str()
                .expect("a utf-8 path")
                .to_string()
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn message(role: Role, content: &str, parts: Vec<Part>) -> Message {
        Message {
            role,
            content: content.to_string(),
            parts,
        }
    }

    #[cfg(unix)]
    fn mode_of(path: &str) -> u32 {
        use std::os::unix::fs::PermissionsExt;
        fs::metadata(path).expect("metadata").permissions().mode() & 0o777
    }

    /// GAP-18: persistence is opt-in, the write is atomic and mode `0600`, the file
    /// carries only the version and the committed messages, and no credential can ride
    /// it however it is spelled.
    #[test]
    fn persistence_is_opt_in_atomic_and_redacts_credentials() {
        let dir = TempDir::new("session");
        let path = dir.path("session.json");

        // Opt-in: a blank path is off and writes nothing, not even an empty file.
        save(
            "",
            &[SessionMessage::capture(
                &message(Role::User, "hello", Vec::new()),
                Some("You"),
            )],
        )
        .expect("a blank path is a no-op");
        assert!(
            !std::path::Path::new(&path).exists(),
            "a blank path writes no file"
        );

        // A configured path writes the v1 document.
        let messages = vec![
            SessionMessage::capture(&message(Role::User, "hello", Vec::new()), Some("You")),
            SessionMessage::capture(
                &message(
                    Role::Agent,
                    "hi",
                    vec![Part::Reasoning {
                        text: "think".to_string(),
                    }],
                ),
                Some("Persona"),
            ),
        ];
        save(&path, &messages).expect("a configured path saves");
        assert!(
            std::path::Path::new(&path).exists(),
            "the session file is created"
        );

        // The file is private from the moment it lands.
        #[cfg(unix)]
        assert_eq!(mode_of(&path), 0o600, "the session file is mode 0600");

        // The document is exactly a version and the messages, and nothing credential-like.
        let text = fs::read_to_string(&path).expect("read back");
        let value: serde_json::Value = serde_json::from_str(&text).expect("valid JSON");
        assert_eq!(value["version"], serde_json::json!(SESSION_VERSION));
        assert_eq!(
            value["messages"].as_array().map(|messages| messages.len()),
            Some(2)
        );
        let lower = text.to_lowercase();
        assert!(
            !lower.contains("api_key"),
            "no api_key field in the session file"
        );
        assert!(
            !lower.contains("api-key"),
            "no api-key field in the session file"
        );
        assert!(
            !lower.contains("sk-"),
            "no key material in the session file"
        );
        assert!(value.get("api_key").is_none(), "no top-level credential");

        // The committed messages round-trip through save and load.
        let loaded = load(&path).expect("load").expect("some messages");
        assert_eq!(loaded, messages);
    }

    /// GAP-18: a Markdown export carries the chat — every label, the content, and the
    /// labelled reasoning/tool-call data — in order, at mode `0600`, and never a key.
    #[test]
    fn chat_export_round_trips_without_api_key() {
        let dir = TempDir::new("export");
        let path = dir.path("export.md");

        let messages = vec![
            SessionMessage::capture(&message(Role::User, "hello", Vec::new()), Some("You")),
            SessionMessage::capture(
                &message(Role::System, "config: secret setting summary", Vec::new()),
                Some("system"),
            ),
            SessionMessage::capture(
                &message(
                    Role::Agent,
                    "the answer",
                    vec![
                        Part::Reasoning {
                            text: "my thinking".to_string(),
                        },
                        Part::ToolCall {
                            id: "call_1".to_string(),
                            name: "lookup".to_string(),
                            arguments: "{\"q\":1}".to_string(),
                        },
                    ],
                ),
                Some("Persona"),
            ),
        ];
        export(&path, &messages, &crate::lang::EN_US).expect("the export writes");
        assert!(
            std::path::Path::new(&path).exists(),
            "the export file is created"
        );

        #[cfg(unix)]
        assert_eq!(mode_of(&path), 0o600, "the export file is mode 0600");

        let text = fs::read_to_string(&path).expect("read back");
        // The chat round-trips: labels, content, and the labelled parts all appear.
        assert!(text.contains("## You"), "the user label heads its block");
        assert!(
            text.contains("## Persona"),
            "the agent label heads its block"
        );
        assert!(text.contains("hello"), "the user content appears");
        assert!(text.contains("the answer"), "the agent content appears");
        assert!(text.contains("### reasoning"), "reasoning is labelled");
        assert!(text.contains("my thinking"), "the reasoning text appears");
        assert!(
            text.contains("### tool call (not executed): lookup"),
            "the tool call is labelled and marked not executed"
        );
        assert!(text.contains("call_1"), "the tool call id appears");
        assert!(
            !text.contains("secret setting summary"),
            "system notices are not exported"
        );

        // No credential ever rides the export.
        let lower = text.to_lowercase();
        assert!(!lower.contains("api_key"), "no api_key in the export");
        assert!(!lower.contains("sk-"), "no key material in the export");

        // The part headings follow the interface language in force.
        let spanish_path = dir.path("export-es.md");
        export(&spanish_path, &messages, &crate::lang::ES_MX).expect("the Spanish export writes");
        let spanish = fs::read_to_string(&spanish_path).expect("read back");
        assert!(
            spanish.contains("### razonamiento"),
            "Spanish reasoning heading"
        );
        assert!(
            spanish.contains("### llamada a herramienta (no ejecutada): lookup"),
            "Spanish tool-call heading"
        );
        assert!(!spanish.contains("sk-"), "no key material in the export");

        // A blank export path writes nothing.
        export("", &messages, &crate::lang::EN_US).expect("a blank path is a no-op");
    }

    #[test]
    fn markdown_export_neutralizes_injected_structure() {
        let dir = TempDir::new("markdown-injection");
        let path = dir.path("export.md");
        let messages = vec![SessionMessage {
            role: "agent".to_string(),
            content: "before\n```\n# injected\n```".to_string(),
            label: Some("Persona\n# injected".to_string()),
            parts: vec![
                Part::Reasoning {
                    text: "`````".to_string(),
                },
                Part::ToolCall {
                    id: "id\n```\n# injected".to_string(),
                    name: "lookup\n# injected".to_string(),
                    arguments: "```".to_string(),
                },
            ],
        }];

        export(&path, &messages, &crate::lang::EN_US).expect("the hostile export writes");
        let text = fs::read_to_string(&path).expect("the export reads");
        assert!(text.contains("Persona \\# injected"));
        assert!(text.contains("lookup \\# injected"));
        assert!(
            text.contains("````text\nbefore\n```\n# injected\n```\n````"),
            "a three-backtick payload gets a four-backtick fence"
        );
        assert!(
            text.contains("``````text"),
            "a five-backtick run gets a six-backtick fence"
        );

        // Anything that looks like a new heading outside a fence is an injection.
        let mut open_fence = 0usize;
        for line in text.lines() {
            let trimmed = line.trim_start();
            let ticks = trimmed.bytes().take_while(|byte| *byte == b'`').count();
            if open_fence > 0 {
                if ticks >= open_fence && trimmed[ticks..].trim().is_empty() {
                    open_fence = 0;
                }
                continue;
            }
            if ticks >= 3 {
                open_fence = ticks;
                continue;
            }
            assert!(
                !trimmed.starts_with("# "),
                "an injected heading escaped its fence or label: {line}"
            );
        }
        assert_eq!(open_fence, 0, "every dynamic fence closes");
    }

    #[test]
    fn session_export_path_collision() {
        let dir = TempDir::new("path-collision");
        let session = dir.path("session.json");
        let export_path = dir.path("export.md");
        let messages = Vec::new();

        export_with_session(&export_path, &session, &messages, &crate::lang::EN_US)
            .expect("blank and distinct paths are accepted");
        assert!(std::path::Path::new(&export_path).exists());

        let alias = dir.path("missing/../export.md");
        let error = export_with_session(&export_path, &alias, &messages, &crate::lang::EN_US)
            .expect_err("the export boundary rejects an alias");
        assert!(matches!(error, SessionError::PathCollision));
        assert_eq!(
            fs::read_to_string(&export_path).expect("the prior export remains readable"),
            "",
            "a rejected export does not replace the prior file"
        );

        export_with_session("", &export_path, &messages, &crate::lang::EN_US)
            .expect("a blank export path is off even when the session path is set");
        export_with_session(&export_path, "", &messages, &crate::lang::EN_US)
            .expect("a blank session path never collides");
    }

    #[test]
    fn redaction_marker_never_reintroduces_the_secret() {
        for secret in ["redacted", "red", "a", "[redacted]", "*"] {
            let message = Message {
                role: Role::Agent,
                content: format!("answer {secret}"),
                parts: vec![
                    Part::Reasoning {
                        text: format!("think {secret}"),
                    },
                    Part::ToolCall {
                        id: format!("id-{secret}"),
                        name: format!("tool-{secret}"),
                        arguments: format!("{{\"key\":\"{secret}\"}}"),
                    },
                ],
            };
            let captured = SessionMessage::capture_redacted(&message, Some(secret), secret);
            assert!(!captured.content.contains(secret), "content for {secret}");
            assert!(
                !captured
                    .label
                    .as_deref()
                    .unwrap_or_default()
                    .contains(secret),
                "label for {secret}"
            );
            for part in &captured.parts {
                match part {
                    Part::Reasoning { text } => {
                        assert!(!text.contains(secret), "reasoning for {secret}")
                    }
                    Part::ToolCall {
                        id,
                        name,
                        arguments,
                    } => {
                        assert!(!id.contains(secret), "id for {secret}");
                        assert!(!name.contains(secret), "name for {secret}");
                        assert!(!arguments.contains(secret), "arguments for {secret}");
                    }
                }
            }
        }
    }

    #[test]
    fn redaction_marker_cannot_reform_the_secret_at_a_boundary() {
        let mut failures = Vec::new();
        for (secret, content) in [
            ("]a", "x]aa"),
            ("a[", "aa["),
            ("a]", "a]a]"),
            ("]]", "x]]]]"),
            ("]", "]]word"),
            ("]*#-x", "key ]*#-x end"),
        ] {
            let marker = redaction_marker(secret);
            if marker.contains(secret) {
                failures.push(format!("marker {marker:?} contains secret {secret:?}"));
            }
            if let (Some(first), Some(last)) = (marker.chars().next(), marker.chars().next_back()) {
                if secret.contains(first) {
                    failures.push(format!(
                        "marker {marker:?} starts with a character from {secret:?}"
                    ));
                }
                if secret.contains(last) {
                    failures.push(format!(
                        "marker {marker:?} ends with a character from {secret:?}"
                    ));
                }
            }

            let message = Message {
                role: Role::Agent,
                content: content.to_string(),
                parts: vec![
                    Part::Reasoning {
                        text: format!("think {content}"),
                    },
                    Part::ToolCall {
                        id: format!("id-{content}"),
                        name: format!("tool-{content}"),
                        arguments: format!("{{\"key\":\"{content}\"}}"),
                    },
                ],
            };
            let captured = SessionMessage::capture_redacted(&message, Some(content), secret);
            if captured.content.contains(secret) {
                failures.push(format!(
                    "content re-formed {secret:?}: {}",
                    captured.content
                ));
            }
            if captured
                .label
                .as_deref()
                .unwrap_or_default()
                .contains(secret)
            {
                failures.push(format!("label re-formed {secret:?}"));
            }
            for part in &captured.parts {
                match part {
                    Part::Reasoning { text } => {
                        if text.contains(secret) {
                            failures.push(format!("reasoning re-formed {secret:?}: {text}"));
                        }
                    }
                    Part::ToolCall {
                        id,
                        name,
                        arguments,
                    } => {
                        if id.contains(secret) {
                            failures.push(format!("id re-formed {secret:?}: {id}"));
                        }
                        if name.contains(secret) {
                            failures.push(format!("name re-formed {secret:?}: {name}"));
                        }
                        if arguments.contains(secret) {
                            failures.push(format!("arguments re-formed {secret:?}: {arguments}"));
                        }
                    }
                }
            }
        }
        assert!(
            failures.is_empty(),
            "redaction boundary failures:\n{}",
            failures.join("\n")
        );
    }

    #[test]
    fn session_writes_stay_within_the_read_cap() {
        assert!(check_session_len(MAX_SESSION_BYTES).is_ok());
        let error = check_session_len(MAX_SESSION_BYTES + 1)
            .expect_err("an oversize write is rejected before touching the target");
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
    }

    #[test]
    fn bounded_filesystem_inputs() {
        let dir = TempDir::new("bounded-session");
        let directory = dir.0.join("directory.json");
        fs::create_dir(&directory).expect("the special-file fixture is a directory");
        let error = load(directory.to_string_lossy().as_ref())
            .expect_err("a directory is not a session file");
        assert!(
            matches!(error, SessionError::Io(ref error) if error.kind() == std::io::ErrorKind::InvalidInput),
            "special files are rejected before opening"
        );

        #[cfg(unix)]
        {
            let fifo = dir.0.join("fifo.json");
            let status = std::process::Command::new("mkfifo")
                .arg(&fifo)
                .status()
                .expect("mkfifo is available for the special-file fixture");
            assert!(status.success());
            let error = load(fifo.to_string_lossy().as_ref())
                .expect_err("a FIFO must not block a session read");
            assert!(
                matches!(error, SessionError::Io(ref error) if error.kind() == std::io::ErrorKind::InvalidInput),
                "the FIFO is rejected from metadata without being opened"
            );
        }

        let under = dir.path("under.json");
        fs::write(
            &under,
            r#"{"version":1,"messages":[{"role":"user","content":"hi","label":"You"}]}"#,
        )
        .expect("the under-cap session is written");
        assert!(
            load(&under).is_ok(),
            "a regular file below the cap still loads"
        );

        let over = dir.path("over.json");
        let file = fs::File::create(&over).expect("the oversize fixture is created");
        file.set_len(MAX_SESSION_BYTES as u64 + 1)
            .expect("the sparse fixture exceeds the session cap");
        let error = load(&over).expect_err("an oversize session is rejected");
        assert!(
            matches!(error, SessionError::Io(ref error) if error.kind() == std::io::ErrorKind::InvalidData),
            "the read is capped independently of metadata.len()"
        );
    }

    #[test]
    fn load_rejects_a_message_without_its_captured_label() {
        let dir = TempDir::new("missing-label");
        let path = dir.path("session.json");
        fs::write(
            &path,
            r#"{"version":1,"messages":[{"role":"user","content":"hi"}]}"#,
        )
        .expect("write malformed fixture");
        assert!(matches!(load(&path), Err(SessionError::Malformed)));
    }
}
