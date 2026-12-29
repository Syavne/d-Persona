//! The interface languages: which one a run speaks, and one static table of every
//! string the interface says in each.
//!
//! [`Texts`] is a struct of fields, not a key-value map: a new string is a new field,
//! and both locale tables must name it before the crate compiles, so a missing
//! translation is a build error rather than a runtime fallback. Tables are `const`,
//! so every string is a `&'static str` and rendering never allocates to fetch one.
//!
//! The en-US table quotes the exact bytes the interface used before a second locale
//! existed, and the tests quote those same bytes — the en-US wording is fixed by the
//! test suite, so a translation change edits only the es-MX table.
//!
//! `Lang::Auto` reads the run's locale exactly once, in [`Config::from_env`] through
//! [`system_locale`]; a stored `Auto` anywhere else reads as [`Lang::EnUs`], because
//! [`Config::texts`] resolves with no locale of its own.
//!
//! [`Config::from_env`]: crate::config::Config::from_env
//! [`Config::texts`]: crate::config::Config::texts

/// The language setting's value: the two locales, plus `Auto`, which stands for the
/// run's own locale at startup and for English (US) afterward.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lang {
    /// Read the locale at startup (see [`system_locale`]); English (US) when the
    /// locale is unset or names no locale this crate has a table for.
    Auto,
    /// English (US).
    EnUs,
    /// Spanish as used in Mexico.
    EsMx,
}

impl Lang {
    /// The order the F2 language row cycles through.
    pub const ORDER: [Lang; 3] = [Lang::Auto, Lang::EnUs, Lang::EsMx];

    /// Legacy row/cycle helper: `en`-prefixed tokens are English and `es`-prefixed ones
    /// Spanish; blank, `auto`, and unknown tokens fall back to `Auto` here. Startup and
    /// F2 commits use `parse_token` through `try_apply`, which rejects invalid non-blank
    /// values instead of using this fallback.
    #[must_use]
    pub fn from_token(raw: &str) -> Self {
        Self::parse_token(raw).unwrap_or(Lang::Auto)
    }

    /// Parse a language token without silently turning a typo into `auto`. Blank and
    /// `auto` retain the startup/row meaning; the existing `en`/`es` locale-shaped
    /// spellings remain accepted for compatibility.
    #[must_use]
    pub fn parse_token(raw: &str) -> Option<Self> {
        let token = raw.trim().to_lowercase().replace('_', "-");
        if token.is_empty() || token == "auto" {
            Some(Lang::Auto)
        } else if token == "en" || (token.starts_with("en-") && token.len() > 3) {
            Some(Lang::EnUs)
        } else if token == "es" || (token.starts_with("es-") && token.len() > 3) {
            Some(Lang::EsMx)
        } else {
            None
        }
    }

    /// The row's and the summary's text for this language: a machine-readable code,
    /// deliberately never translated so a notice about the setting names it the same
    /// way in either interface language.
    #[must_use]
    pub fn token(self) -> &'static str {
        match self {
            Lang::Auto => "auto",
            Lang::EnUs => "en-US",
            Lang::EsMx => "es-MX",
        }
    }

    /// The locale this setting speaks: itself once it names one, `locale`'s language
    /// when it is `Auto` (`es`-prefixed locales read as Mexican Spanish, everything
    /// else — including `None` — as English). A caller that is not the startup pass
    /// passes `None`, which is what keeps a stored `Auto` reading as English rather
    /// than re-reading the environment mid-run.
    #[must_use]
    pub fn resolve(self, locale: Option<&str>) -> Self {
        match self {
            Lang::EnUs | Lang::EsMx => self,
            Lang::Auto => match locale {
                Some(locale) if locale.to_lowercase().starts_with("es") => Lang::EsMx,
                _ => Lang::EnUs,
            },
        }
    }

    /// The language one step forward in [`Lang::ORDER`], wrapping.
    #[must_use]
    pub fn next(self) -> Self {
        Self::ORDER[(Self::ORDER
            .iter()
            .position(|lang| *lang == self)
            .unwrap_or(0)
            + 1)
            % Self::ORDER.len()]
    }

    /// The language one step back in [`Lang::ORDER`], wrapping.
    #[must_use]
    pub fn previous(self) -> Self {
        let index = Self::ORDER
            .iter()
            .position(|lang| *lang == self)
            .unwrap_or(0);
        Self::ORDER[(index + Self::ORDER.len() - 1) % Self::ORDER.len()]
    }
}

/// The run's own locale, `LC_ALL` over `LANG`, blanks treated as unset. Read once, at
/// startup, by `Config::from_env`.
#[must_use]
pub fn system_locale() -> Option<String> {
    ["LC_ALL", "LANG"]
        .into_iter()
        .filter_map(|key| std::env::var(key).ok())
        .find(|value| !value.trim().is_empty())
}

/// One row of the help screen: the keys that trigger an action and what the action is.
pub struct HelpRow {
    pub keys: &'static str,
    pub action: &'static str,
}

/// A titled group of [`HelpRow`]s, so the help screen reads as sections rather than one
/// undifferentiated list of keys.
pub struct HelpSection {
    pub title: &'static str,
    pub rows: &'static [HelpRow],
}

/// Every string the interface says, in one language. Field names say where the
/// string is shown. Templates carry positional `{}` placeholders in the order each
/// call site's comment fixes; Spanish may order them differently inside its own
/// table without touching a call site. The help screen's rows are static slices rather
/// than single strings, so its key column and its actions stay separate data.
pub struct Texts {
    /// The footer's lower-left key hint: the way into the help screen, and the only
    /// hint the footer carries.
    pub help_hint: &'static str,
    /// The input box's bottom title and prompt title.
    pub esc_clears_input: &'static str,
    pub input_prompt: &'static str,
    /// The in-flight markers appended to the prompt title.
    pub waiting: &'static str,
    pub streaming: &'static str,
    /// The popup titles, spaced as the block draws them.
    pub config_title: &'static str,
    pub characters_title: &'static str,
    pub scenario_title: &'static str,
    pub greeting_title: &'static str,
    pub persona_title: &'static str,
    pub help_title: &'static str,
    /// The popups' bottom key hints. The picker's opening step has no hint of its own:
    /// its keys are the scenario step's exactly — Enter selects, Esc cancels, Tab moves,
    /// Left goes back — so a second string would only be a second thing to keep in step.
    pub config_keys_hint: &'static str,
    pub characters_keys_hint: &'static str,
    pub scenario_keys_hint: &'static str,
    pub persona_keys_hint: &'static str,
    pub help_keys_hint: &'static str,
    /// The help screen's groups: every key the app defines, under the context it acts in.
    pub help_sections: &'static [HelpSection],
    /// The picker's way-out rows: the cards and the scenarios each lead with this one.
    /// The opening step has no way-out row at all, so its rows are the card's openings
    /// themselves and there is no placeholder string for it to need.
    pub none_row: &'static str,
    /// The app's own actor labels.
    pub system_label: &'static str,
    pub summary_label: &'static str,
    /// The labels a typed part's block carries: reasoning, and a tool call the
    /// app never executes.
    pub part_reasoning_label: &'static str,
    pub part_tool_call_label: &'static str,
    /// Fallback heading for a stored message that carries no captured label (the
    /// loader rejects such files; this is the direct-export safety net).
    pub export_unlabeled: &'static str,
    /// The persona screen's section headings.
    pub section_character: &'static str,
    pub section_description: &'static str,
    pub section_personality: &'static str,
    pub section_scenario: &'static str,
    pub section_scenarios: &'static str,
    pub section_notes: &'static str,
    pub section_post_history: &'static str,
    pub section_file: &'static str,
    /// The configuration screen's row labels.
    pub label_base_url: &'static str,
    pub label_model: &'static str,
    pub label_api_key: &'static str,
    pub label_stream: &'static str,
    pub label_context_limit: &'static str,
    pub label_user_name: &'static str,
    pub label_agent_name: &'static str,
    pub label_characters_dir: &'static str,
    pub label_language: &'static str,
    pub label_portrait: &'static str,
    pub label_connect_timeout: &'static str,
    pub label_read_timeout: &'static str,
    pub label_plain_timeout: &'static str,
    pub label_retry_policy: &'static str,
    pub label_session_file: &'static str,
    pub label_export_file: &'static str,
    /// The notices the app state itself pushes. `notice_agent_error` takes
    /// `(error, kept_suffix)`; `notice_agent_error_retry` and `char_scenario` take
    /// `(error)` and `(name, scenario)` respectively; `notice_recap_blocked` takes
    /// `(failures, prompt, ceiling)`.
    pub notice_reply_canceled: &'static str,
    pub notice_agent_error: &'static str,
    pub notice_agent_error_retry: &'static str,
    pub notice_agent_error_kept_suffix: &'static str,
    pub notice_recap_blocked: &'static str,
    pub char_none: &'static str,
    pub char_set: &'static str,
    pub char_scenario: &'static str,
    /// The configuration summary: `(base, model, stream, budget, you, agent,
    /// characters, language, portrait, key, connect, read, plain, retry, session, export)`, the parts
    /// not already in the draft's own values coming from the fields below.
    pub summary_template: &'static str,
    pub summary_none_echo: &'static str,
    pub summary_none: &'static str,
    pub summary_off: &'static str,
    pub summary_unlimited: &'static str,
    pub summary_key_set: &'static str,
    pub summary_key_unset: &'static str,
    /// Whether a session or export path is configured: set or none, never the path.
    pub summary_path_set: &'static str,
    pub summary_path_none: &'static str,
    /// The notices the event loop pushes.
    pub loop_agent_error: &'static str,
    pub notice_finish_length: &'static str,
    pub notice_finish_content_filter: &'static str,
    /// Request-only middle trim: `(omitted tokens)`.
    pub notice_request_trimmed: &'static str,
    /// The request-only trim could not make the request fit; no placeholders.
    pub notice_request_trim_failed: &'static str,
    /// A reply carried an unsupported or malformed part: `(problems joined)`.
    pub notice_part_problem: &'static str,
    /// A rate-limited response is being retried once: `(delay ms)`.
    pub notice_retry_scheduled: &'static str,
    /// A policy-eligible retry was skipped: `(reason)`.
    pub notice_retry_skipped: &'static str,
    /// Localized reasons for a skipped Retry-After policy retry.
    pub retry_skip_delay_too_long: &'static str,
    pub retry_skip_http_date: &'static str,
    pub retry_skip_missing: &'static str,
    pub retry_skip_invalid: &'static str,
    pub retry_skip_negative: &'static str,
    /// The session file was rejected: `(reason)`. Persistence is off for this run.
    pub notice_session_rejected: &'static str,
    /// The session file could not be written: `(reason)`. The prior file is intact.
    pub notice_session_write_failed: &'static str,
    /// The session path now points at a file this run does not own; no placeholders.
    pub notice_session_path_paused: &'static str,
    /// Session and export paths resolve to the same file; no placeholders.
    pub notice_session_export_collision: &'static str,
    /// Ctrl-E pressed with no export path configured; no placeholders.
    pub notice_export_unset: &'static str,
    /// The export could not be written: `(reason)`. The prior file is intact.
    pub notice_export_failed: &'static str,
    /// Invalid F2/startup setting: `(field label, rejected value)`.
    pub config_invalid: &'static str,
    pub char_scan_failed: &'static str,
    pub input_error: &'static str,
    pub chars_unreadable: &'static str,
    pub chars_skipped: &'static str,
    pub chars_not_directory: &'static str,
    pub over_budget: &'static str,
    /// The echo placeholder's startup note and its recap stand-in.
    pub placeholder_note: &'static str,
    pub placeholder_summary: &'static str,
    /// The instruction appended to the request's leading system message telling the
    /// model which language to answer in. English (US) carries none: it is the
    /// endpoint's own default, and an instruction that asks for nothing still costs
    /// a prompt's worth of tokens. The text itself is written in English on purpose —
    /// instruction-following is most reliable in the language the rest of the prompt
    /// is composed in — and only names the language to answer in.
    pub reply_language_note: Option<&'static str>,
    /// The heading labelling the block that says who the user is, which the request
    /// carries beside the character prompt. Unlike the note above, it is translated: a
    /// heading names a block rather than instructing the model, and a Spanish prompt
    /// whose user profile is labelled in English reads as part of the character.
    pub about_user_heading: &'static str,
}

/// English (US). The bytes here are the ones the interface has always shown, and the
/// test suite quotes them; changing them is a wording decision, not a translation one.
pub const EN_US: Texts = Texts {
    help_hint: "<F1> help",
    esc_clears_input: "Esc clears input",
    input_prompt: "Type a message, Enter to send. Ctrl-J: newline. Ctrl-C to quit.",
    waiting: "(waiting...)",
    streaming: "(streaming...)",
    config_title: " configuration ",
    characters_title: " characters ",
    scenario_title: " scenario ",
    greeting_title: " opening ",
    persona_title: " persona ",
    help_title: " help ",
    config_keys_hint: " Enter applies · Esc cancels · Tab field · ←/→ edit/cycle ",
    characters_keys_hint: " Enter selects · Esc cancels · Tab move ",
    scenario_keys_hint: " Enter selects · Esc cancels · Tab move · ← back ",
    persona_keys_hint: " ↑↓ line · PgUp/PgDn page · Home top · Esc closes ",
    help_keys_hint: " ↑↓ line · PgUp/PgDn page · Home top · Esc closes ",
    help_sections: &[
        HelpSection {
            title: "Global",
            rows: &[
                HelpRow {
                    keys: "F1",
                    action: "Open this help; Esc or F1 closes it.",
                },
                HelpRow {
                    keys: "F2",
                    action: "Open the configuration screen.",
                },
                HelpRow {
                    keys: "F3",
                    action: "Open the character picker, when a character directory is set.",
                },
                HelpRow {
                    keys: "F4",
                    action: "Show the character in play, when there is one.",
                },
                HelpRow {
                    keys: "Ctrl-C",
                    action: "Quit the app.",
                },
                HelpRow {
                    keys: "Ctrl-X",
                    action: "Stop the reply being generated; text already on screen stays.",
                },
                HelpRow {
                    keys: "Ctrl-E",
                    action: "Export the conversation to the Markdown export path; a notice appears when it is unset.",
                },
            ],
        },
        HelpSection {
            title: "Chat",
            rows: &[
                HelpRow {
                    keys: "Enter",
                    action: "Send the message; blank input is ignored. A message sent while a reply is still streaming is queued behind it.",
                },
                HelpRow {
                    keys: "Ctrl-J / Shift-Enter",
                    action: "Insert a newline; Ctrl-J works on every terminal.",
                },
                HelpRow {
                    keys: "Esc",
                    action: "Clear the input line.",
                },
                HelpRow {
                    keys: "Backspace",
                    action: "Delete before the composer caret.",
                },
                HelpRow {
                    keys: "Left / Right",
                    action: "Move the composer caret.",
                },
                HelpRow {
                    keys: "Paste",
                    action: "Insert bracketed paste literally at the caret; line endings are normalized.",
                },
                HelpRow {
                    keys: "Up / Down",
                    action: "Scroll the history one line. The mouse wheel scrolls the same way.",
                },
                HelpRow {
                    keys: "Mouse wheel",
                    action: "Scroll history, help, or persona text. Hold Shift (or the terminal's selection override) to select and copy natively.",
                },
                HelpRow {
                    keys: "PgUp / PgDn",
                    action: "Scroll the history half a screen.",
                },
                HelpRow {
                    keys: "Home / End",
                    action: "Jump to the oldest or the newest line of the history.",
                },
                HelpRow {
                    keys: "quit + Enter",
                    action: "Type quit and press Enter to exit.",
                },
            ],
        },
        HelpSection {
            title: "Configuration (F2)",
            rows: &[
                HelpRow {
                    keys: "Tab / Shift-Tab / Up / Down",
                    action: "Walk the rows.",
                },
                HelpRow {
                    keys: "Left / Right",
                    action: "Move the caret on typed rows; toggle Stream or cycle Language, Portrait, and Retry policy.",
                },
                HelpRow {
                    keys: "Backspace",
                    action: "Delete before the caret; pasted line breaks become spaces.",
                },
                HelpRow {
                    keys: "Mouse wheel",
                    action: "Ignored here; F2 remains keyboard-only.",
                },
                HelpRow {
                    keys: "Enter",
                    action: "Apply the changes; an unchanged draft just closes.",
                },
                HelpRow {
                    keys: "Esc / F2",
                    action: "Close without applying.",
                },
            ],
        },
        HelpSection {
            title: "Characters (F3)",
            rows: &[
                HelpRow {
                    keys: "Tab / Shift-Tab / Up / Down",
                    action: "Walk the cards, scenarios, or openings.",
                },
                HelpRow {
                    keys: "Enter",
                    action: "Select the marked row; another character starts a fresh conversation.",
                },
                HelpRow {
                    keys: "Left",
                    action: "Go back a step: openings to scenarios, scenarios to cards.",
                },
                HelpRow {
                    keys: "Esc / F3",
                    action: "Close without choosing.",
                },
            ],
        },
        HelpSection {
            title: "Persona (F4)",
            rows: &[
                HelpRow {
                    keys: "Up / Down",
                    action: "Scroll one line.",
                },
                HelpRow {
                    keys: "PgUp / PgDn",
                    action: "Scroll half a screen.",
                },
                HelpRow {
                    keys: "Home",
                    action: "Jump to the first line.",
                },
                HelpRow {
                    keys: "Esc / F4",
                    action: "Close.",
                },
            ],
        },
        HelpSection {
            title: "Help (F1)",
            rows: &[
                HelpRow {
                    keys: "Up / Down",
                    action: "Scroll one line.",
                },
                HelpRow {
                    keys: "PgUp / PgDn",
                    action: "Scroll half a screen.",
                },
                HelpRow {
                    keys: "Home",
                    action: "Jump to the first line.",
                },
                HelpRow {
                    keys: "Esc / F1",
                    action: "Close.",
                },
                HelpRow {
                    keys: "Shift-F1",
                    action: "Open or close this help on a terminal that reserves F1 for itself, like Terminator.",
                },
            ],
        },
        HelpSection {
            title: "Reliability",
            rows: &[
                HelpRow {
                    keys: "Context",
                    action: "A 413 at the context ceiling, or validated 400/422 context evidence, can trigger one atomic recap; 401/403/429 never do.",
                },
                HelpRow {
                    keys: "Oversized turn",
                    action: "A lone oversized turn uses a request-only middle trim; stored history stays unchanged.",
                },
                HelpRow {
                    keys: "Actor labels",
                    action: "Each committed turn keeps its actor label; card path identity keeps duplicate names distinct.",
                },
            ],
        },
    ],
    none_row: "(none)",
    system_label: "system",
    summary_label: "summary",
    part_reasoning_label: "reasoning",
    part_tool_call_label: "tool call (not executed)",
    export_unlabeled: "message",
    section_character: "Character",
    section_description: "Description",
    section_personality: "Personality",
    section_scenario: "Scenario",
    section_scenarios: "Scenarios",
    section_notes: "Notes",
    section_post_history: "After the conversation",
    section_file: "File",
    label_base_url: "Base URL",
    label_model: "Model",
    label_api_key: "API key",
    label_stream: "Stream",
    label_context_limit: "Context limit",
    label_user_name: "Your name",
    label_agent_name: "Agent name",
    label_characters_dir: "Characters dir",
    label_language: "Language",
    label_portrait: "Portrait",
    label_connect_timeout: "Connect timeout",
    label_read_timeout: "Read timeout",
    label_plain_timeout: "Plain timeout",
    label_retry_policy: "Retry policy",
    label_session_file: "Session file",
    label_export_file: "Export file",
    notice_reply_canceled: "reply canceled",
    notice_agent_error: "agent error: {}{}",
    notice_agent_error_retry: "agent error: {} · message back in the input line, Enter to try again",
    notice_agent_error_kept_suffix: " · message kept in the history",
    notice_recap_blocked: "recaps failed {} times in a row · sending without a recap from here · the conversation costs {} tokens of a {} budget · raise the token limit on F2, or use a model with a bigger window",
    char_none: "character: none",
    char_set: "character: {}",
    char_scenario: "character: {} · scenario: {}",
    summary_template: "config: base {} · model {} · stream {} · context {} · you {} · agent {} · chars {} · language {} · portrait {} · key {} · connect {} · read {} · plain {} · retry {} · session {} · export {}",
    summary_none_echo: "(none: echo)",
    summary_none: "(none)",
    summary_off: "(off)",
    summary_unlimited: "unlimited",
    summary_key_set: "set",
    summary_key_unset: "unset",
    summary_path_set: "set",
    summary_path_none: "none",
    loop_agent_error: "agent error: {}",
    notice_finish_length: "response stopped because the token limit was reached",
    notice_finish_content_filter: "response stopped because of a content filter",
    notice_request_trimmed: "request copy: middle of a turn omitted ({} tokens); stored history is unchanged",
    notice_request_trim_failed: "request still exceeds the context limit after middle trim",
    notice_part_problem: "reply carried an unsupported or malformed part: {}",
    notice_retry_scheduled: "rate-limited; retrying once after {} ms",
    notice_retry_skipped: "rate-limited; retry skipped ({})",
    retry_skip_delay_too_long: "Retry-After above 30 s",
    retry_skip_http_date: "HTTP-date Retry-After",
    retry_skip_missing: "missing Retry-After",
    retry_skip_invalid: "invalid Retry-After",
    retry_skip_negative: "negative Retry-After",
    notice_session_rejected: "session file rejected ({}); left untouched, persistence off for this run",
    notice_session_write_failed: "session file write failed ({}); the previous file is intact",
    notice_session_path_paused: "session path now points at a file this run does not own; persistence paused",
    notice_session_export_collision: "session and export paths must differ",
    notice_export_unset: "no export path is set; configure the Export file row or DP_EXPORT_FILE",
    notice_export_failed: "export write failed ({}); the previous file is intact",
    config_invalid: "invalid {} value: {}",
    char_scan_failed: "character scan failed: {}",
    input_error: "input error: {}",
    chars_unreadable: "characters: cannot read {}",
    chars_skipped: "characters: skipped {} as unreadable",
    chars_not_directory: "characters: {} is not a directory",
    over_budget: "server reported {} tokens over the {} budget",
    placeholder_note: "No agent endpoint configured (the base URL is blank); using the echo placeholder. Press F2 and set a base URL and model to use a real endpoint (Ollama /v1, llama.cpp server, OpenRouter, OpenAI).",
    placeholder_summary: "(earlier messages were dropped to fit the context limit)",
    reply_language_note: None,
    about_user_heading: "About the user",
};

/// Spanish as used in Mexico.
pub const ES_MX: Texts = Texts {
    help_hint: "<F1> ayuda",
    esc_clears_input: "Esc limpia la entrada",
    input_prompt: "Escribe un mensaje, Enter envía. Ctrl-J: nueva línea. Ctrl-C sale.",
    waiting: "(esperando...)",
    streaming: "(generando...)",
    config_title: " configuración ",
    characters_title: " personajes ",
    scenario_title: " escenario ",
    greeting_title: " apertura ",
    persona_title: " personaje ",
    help_title: " ayuda ",
    config_keys_hint: " Enter aplica · Esc cancela · Tab campo · ←/→ edita/cicla ",
    characters_keys_hint: " Enter elige · Esc cancela · Tab mueve ",
    scenario_keys_hint: " Enter elige · Esc cancela · Tab mueve · ← vuelve ",
    persona_keys_hint: " ↑↓ línea · PgUp/PgDn página · Home arriba · Esc cierra ",
    help_keys_hint: " ↑↓ línea · PgUp/PgDn página · Home arriba · Esc cierra ",
    help_sections: &[
        HelpSection {
            title: "General",
            rows: &[
                HelpRow {
                    keys: "F1",
                    action: "Abre esta ayuda; Esc o F1 la cierra.",
                },
                HelpRow {
                    keys: "F2",
                    action: "Abre la pantalla de configuración.",
                },
                HelpRow {
                    keys: "F3",
                    action: "Abre el selector de personajes, si hay una carpeta de personajes.",
                },
                HelpRow {
                    keys: "F4",
                    action: "Muestra el personaje en juego, si hay uno.",
                },
                HelpRow {
                    keys: "Ctrl-C",
                    action: "Sale de la aplicación.",
                },
                HelpRow {
                    keys: "Ctrl-X",
                    action: "Detiene la respuesta en curso; el texto ya mostrado se queda.",
                },
                HelpRow {
                    keys: "Ctrl-E",
                    action: "Exporta la conversación a la ruta de exportación Markdown; aparece un aviso cuando no está fijada.",
                },
            ],
        },
        HelpSection {
            title: "Chat",
            rows: &[
                HelpRow {
                    keys: "Enter",
                    action: "Envía el mensaje; la entrada vacía se ignora. Un mensaje enviado mientras llega una respuesta espera su turno.",
                },
                HelpRow {
                    keys: "Ctrl-J / Shift-Enter",
                    action: "Inserta una nueva línea; Ctrl-J funciona en cualquier terminal.",
                },
                HelpRow {
                    keys: "Esc",
                    action: "Limpia la línea de entrada.",
                },
                HelpRow {
                    keys: "Backspace",
                    action: "Borra antes del cursor del compositor.",
                },
                HelpRow {
                    keys: "Left / Right",
                    action: "Mueve el cursor del compositor.",
                },
                HelpRow {
                    keys: "Paste",
                    action: "Inserta el pegado con corchetes literalmente en el cursor; normaliza los saltos de línea.",
                },
                HelpRow {
                    keys: "Up / Down",
                    action: "Desplaza el historial una línea. La rueda del ratón hace lo mismo.",
                },
                HelpRow {
                    keys: "Mouse wheel",
                    action: "Desplaza el historial, la ayuda o el personaje. Mantén Mayús (o la alternativa del terminal) para seleccionar y copiar.",
                },
                HelpRow {
                    keys: "PgUp / PgDn",
                    action: "Desplaza el historial media pantalla.",
                },
                HelpRow {
                    keys: "Home / End",
                    action: "Salta a la línea más antigua o a la más reciente del historial.",
                },
                HelpRow {
                    keys: "quit + Enter",
                    action: "Escribe quit y pulsa Enter para salir.",
                },
            ],
        },
        HelpSection {
            title: "Configuración (F2)",
            rows: &[
                HelpRow {
                    keys: "Tab / Shift-Tab / Up / Down",
                    action: "Recorre las filas.",
                },
                HelpRow {
                    keys: "Left / Right",
                    action: "Mueve el cursor en filas de texto; activa Flujo o cambia Idioma, Retrato y Reintentos.",
                },
                HelpRow {
                    keys: "Backspace",
                    action: "Borra antes del cursor; los saltos de línea pegados se convierten en espacios.",
                },
                HelpRow {
                    keys: "Mouse wheel",
                    action: "Ignorada aquí; F2 sigue siendo solo con teclado.",
                },
                HelpRow {
                    keys: "Enter",
                    action: "Aplica los cambios; un borrador sin cambios solo se cierra.",
                },
                HelpRow {
                    keys: "Esc / F2",
                    action: "Cierra sin aplicar.",
                },
            ],
        },
        HelpSection {
            title: "Personajes (F3)",
            rows: &[
                HelpRow {
                    keys: "Tab / Shift-Tab / Up / Down",
                    action: "Recorre los personajes, escenarios o aperturas.",
                },
                HelpRow {
                    keys: "Enter",
                    action: "Elige la fila marcada; otro personaje abre una conversación nueva.",
                },
                HelpRow {
                    keys: "Left",
                    action: "Vuelve un paso: de aperturas a escenarios, de escenarios a personajes.",
                },
                HelpRow {
                    keys: "Esc / F3",
                    action: "Cierra sin elegir.",
                },
            ],
        },
        HelpSection {
            title: "Personaje (F4)",
            rows: &[
                HelpRow {
                    keys: "Up / Down",
                    action: "Desplaza una línea.",
                },
                HelpRow {
                    keys: "PgUp / PgDn",
                    action: "Desplaza media pantalla.",
                },
                HelpRow {
                    keys: "Home",
                    action: "Salta a la primera línea.",
                },
                HelpRow {
                    keys: "Esc / F4",
                    action: "Cierra.",
                },
            ],
        },
        HelpSection {
            title: "Ayuda (F1)",
            rows: &[
                HelpRow {
                    keys: "Up / Down",
                    action: "Desplaza una línea.",
                },
                HelpRow {
                    keys: "PgUp / PgDn",
                    action: "Desplaza media pantalla.",
                },
                HelpRow {
                    keys: "Home",
                    action: "Salta a la primera línea.",
                },
                HelpRow {
                    keys: "Esc / F1",
                    action: "Cierra.",
                },
                HelpRow {
                    keys: "Shift-F1",
                    action: "Abre o cierra esta ayuda en una terminal que reserve F1, como Terminator.",
                },
            ],
        },
        HelpSection {
            title: "Fiabilidad",
            rows: &[
                HelpRow {
                    keys: "Contexto",
                    action: "Un 413 en el límite del contexto, o evidencia validada de 400/422, puede provocar un resumen atómico; 401/403/429 nunca lo hacen.",
                },
                HelpRow {
                    keys: "Turno excesivo",
                    action: "Un turno excesivo usa un recorte central de solo la solicitud; el historial guardado no cambia.",
                },
                HelpRow {
                    keys: "Etiquetas de actores",
                    action: "Cada turno guardado conserva su etiqueta; la identidad por ruta distingue nombres duplicados.",
                },
            ],
        },
    ],
    none_row: "(ninguno)",
    system_label: "sistema",
    summary_label: "resumen",
    part_reasoning_label: "razonamiento",
    part_tool_call_label: "llamada a herramienta (no ejecutada)",
    export_unlabeled: "mensaje",
    section_character: "Personaje",
    section_description: "Descripción",
    section_personality: "Personalidad",
    section_scenario: "Escenario",
    section_scenarios: "Escenarios",
    section_notes: "Notas",
    section_post_history: "Después de la conversación",
    section_file: "Archivo",
    label_base_url: "URL base",
    label_model: "Modelo",
    label_api_key: "Clave API",
    label_stream: "Flujo",
    label_context_limit: "Límite de contexto",
    label_user_name: "Tu nombre",
    label_agent_name: "Nombre del agente",
    label_characters_dir: "Carpeta de personajes",
    label_language: "Idioma",
    label_portrait: "Retrato",
    label_connect_timeout: "Tiempo de conexión",
    label_read_timeout: "Tiempo de lectura",
    label_plain_timeout: "Tiempo de respuesta",
    label_retry_policy: "Reintentos",
    label_session_file: "Archivo de sesión",
    label_export_file: "Exportación",
    notice_reply_canceled: "respuesta cancelada",
    notice_agent_error: "error del agente: {}{}",
    notice_agent_error_retry: "error del agente: {} · el mensaje volvió a la línea de entrada, Enter para reintentar",
    notice_agent_error_kept_suffix: " · el mensaje quedó en el historial",
    notice_recap_blocked: "los resúmenes fallaron {} veces seguidas · se enviará sin resumen · la conversación cuesta {} tokens de un presupuesto de {} · sube el límite de tokens en F2 o usa un modelo con más contexto",
    char_none: "personaje: ninguno",
    char_set: "personaje: {}",
    char_scenario: "personaje: {} · escenario: {}",
    summary_template: "config: url {} · modelo {} · flujo {} · contexto {} · tú {} · agente {} · personajes {} · idioma {} · retrato {} · clave {} · conexión {} · lectura {} · respuesta {} · reintentos {} · sesión {} · exportación {}",
    summary_none_echo: "(ninguna: eco)",
    summary_none: "(ninguno)",
    summary_off: "(desactivado)",
    summary_unlimited: "sin límite",
    summary_key_set: "puesta",
    summary_key_unset: "sin poner",
    summary_path_set: "definida",
    summary_path_none: "ninguna",
    loop_agent_error: "error del agente: {}",
    notice_finish_length: "la respuesta se detuvo porque se alcanzó el límite de tokens",
    notice_finish_content_filter: "la respuesta se detuvo por un filtro de contenido",
    notice_request_trimmed: "copia de la solicitud: se omitió la parte central de un turno ({} tokens); el historial guardado no cambia",
    notice_request_trim_failed: "la solicitud todavía excede el límite de contexto después del recorte central",
    notice_part_problem: "la respuesta trajo una parte no admitida o mal formada: {}",
    notice_retry_scheduled: "límite de solicitudes; reintentando una vez tras {} ms",
    notice_retry_skipped: "límite de solicitudes; reintento omitido ({})",
    retry_skip_delay_too_long: "Retry-After mayor de 30 s",
    retry_skip_http_date: "Retry-After con fecha HTTP",
    retry_skip_missing: "falta Retry-After",
    retry_skip_invalid: "Retry-After no válido",
    retry_skip_negative: "Retry-After negativo",
    notice_session_rejected: "archivo de sesión rechazado ({}); se dejó intacto y la persistencia queda desactivada en esta ejecución",
    notice_session_write_failed: "no se pudo escribir el archivo de sesión ({}); el archivo anterior está intacto",
    notice_session_path_paused: "la ruta de sesión ahora apunta a un archivo que esta ejecución no posee; persistencia en pausa",
    notice_session_export_collision: "las rutas de sesión y exportación deben ser diferentes",
    notice_export_unset: "no hay ruta de exportación; configura la fila Exportación o DP_EXPORT_FILE",
    notice_export_failed: "no se pudo escribir la exportación ({}); el archivo anterior está intacto",
    config_invalid: "valor {} no válido: {}",
    char_scan_failed: "personajes: el escaneo falló: {}",
    input_error: "error de entrada: {}",
    chars_unreadable: "personajes: no se puede leer {}",
    chars_skipped: "personajes: se omitieron {} por ilegibles",
    chars_not_directory: "personajes: {} no es una carpeta",
    over_budget: "el servidor reportó {} tokens sobre el presupuesto de {}",
    placeholder_note: "No hay endpoint configurado (la URL base está en blanco); responde el simulador de eco. Pulsa F2 y define una URL base y un modelo para usar un endpoint real (Ollama /v1, llama.cpp server, OpenRouter, OpenAI).",
    placeholder_summary: "(los mensajes anteriores se descartaron para caber en el límite de contexto)",
    reply_language_note: Some(
        "Always respond in Spanish as used in Mexico, whatever language the user writes in.",
    ),
    about_user_heading: "Sobre el usuario",
};

/// The table for a language.
#[must_use]
pub fn texts(lang: Lang) -> &'static Texts {
    match lang {
        Lang::Auto | Lang::EnUs => &EN_US,
        Lang::EsMx => &ES_MX,
    }
}

/// Weave `values` into a template's `{}` placeholders, in order. The tables'
/// templates are data rather than literals, which rules out `format!`, and
/// positional placeholders let each table order the values its own way;
/// [`Texts`]'s field comments fix what each call site passes. A value past the
/// last placeholder is dropped, and a template whose braces outnumber the values
/// loses its tail — neither happens unless a table drifts from its call site,
/// which the test pinning every template's brace count is there to catch.
#[must_use]
pub fn fill(template: &str, values: &[&dyn std::fmt::Display]) -> String {
    let mut parts = template.split("{}");
    let mut filled = String::new();
    if let Some(part) = parts.next() {
        filled.push_str(part);
    }
    for (value, part) in values.iter().zip(parts) {
        filled.push_str(&value.to_string());
        filled.push_str(part);
    }
    filled
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_follows_the_locale_at_startup() {
        assert_eq!(Lang::Auto.resolve(Some("es_MX.UTF-8")), Lang::EsMx);
        assert_eq!(Lang::Auto.resolve(Some("es")), Lang::EsMx);
        assert_eq!(Lang::Auto.resolve(Some("es-419")), Lang::EsMx);
        assert_eq!(Lang::Auto.resolve(Some("en_US.UTF-8")), Lang::EnUs);
        assert_eq!(Lang::Auto.resolve(Some("de_DE.UTF-8")), Lang::EnUs);
        assert_eq!(
            Lang::Auto.resolve(None),
            Lang::EnUs,
            "no locale of its own, so the fallback language"
        );
    }

    #[test]
    fn a_named_language_ignores_the_locale() {
        assert_eq!(Lang::EnUs.resolve(Some("es_MX.UTF-8")), Lang::EnUs);
        assert_eq!(Lang::EsMx.resolve(None), Lang::EsMx);
    }

    #[test]
    fn row_tokens_round_trip_through_parsing() {
        for lang in Lang::ORDER {
            assert_eq!(Lang::from_token(lang.token()), lang);
        }
    }

    #[test]
    fn parsing_accepts_locale_shaped_tokens_and_blanks() {
        assert_eq!(Lang::from_token("es-MX"), Lang::EsMx);
        assert_eq!(Lang::from_token(" es_mx "), Lang::EsMx, "case and blanks");
        assert_eq!(Lang::from_token("EN-us"), Lang::EnUs);
        assert_eq!(Lang::from_token("auto"), Lang::Auto);
        assert_eq!(Lang::parse_token("english"), None);
        assert_eq!(Lang::parse_token("esperanto"), None);
        assert_eq!(Lang::parse_token("es-419"), Some(Lang::EsMx));
        assert_eq!(Lang::from_token(""), Lang::Auto);
        assert_eq!(
            Lang::from_token("klingon"),
            Lang::Auto,
            "an unknown token is auto"
        );
    }

    #[test]
    fn cycling_walks_the_rows_order_and_wraps() {
        assert_eq!(Lang::EnUs.next(), Lang::EsMx);
        assert_eq!(
            Lang::EsMx.next(),
            Lang::Auto,
            "the row wraps rather than sticking"
        );
        assert_eq!(Lang::Auto.next(), Lang::EnUs);
        assert_eq!(Lang::EnUs.previous(), Lang::Auto);
        assert_eq!(
            Lang::Auto.previous(),
            Lang::EsMx,
            "and wraps back the other way"
        );
    }

    #[test]
    fn every_template_holds_the_placeholders_its_call_site_passes() {
        // The struct guarantees both tables define every field; this pins the one
        // thing a table can still get wrong on its own: a template whose brace count
        // stops matching the arguments its call site formats.
        for t in [&EN_US, &ES_MX] {
            assert_eq!(braces(t.notice_agent_error), 2, "error, kept suffix");
            assert_eq!(braces(t.notice_agent_error_retry), 1, "error");
            assert_eq!(
                braces(t.notice_recap_blocked),
                3,
                "failures, prompt tokens, ceiling"
            );
            assert_eq!(braces(t.char_set), 1, "name");
            assert_eq!(braces(t.char_scenario), 2, "name, scenario");
            assert_eq!(
                braces(t.summary_template),
                16,
                "the sixteen reported values"
            );
            assert_eq!(braces(t.loop_agent_error), 1, "error");
            assert_eq!(braces(t.char_scan_failed), 1, "error");
            assert_eq!(braces(t.input_error), 1, "error");
            assert_eq!(braces(t.chars_unreadable), 1, "directory");
            assert_eq!(braces(t.chars_skipped), 1, "names");
            assert_eq!(braces(t.chars_not_directory), 1, "path");
            assert_eq!(braces(t.over_budget), 2, "total, budget");
            assert_eq!(braces(t.char_none), 0, "the clear row needs no value");
        }
    }

    /// The `{}` placeholders in a template. A stray or missing brace would make the
    /// runtime `format!` panic or misread an argument, and only this test would say
    /// which table did it.
    fn braces(template: &str) -> usize {
        template.matches("{}").count()
    }

    #[test]
    fn fill_weaves_values_in_order() {
        assert_eq!(fill("a {} b {} c", &[&1, &"two"]), "a 1 b two c");
        assert_eq!(fill("no holes", &[]), "no holes");
        assert_eq!(
            fill("{}+{}", &[&1]),
            "1+",
            "a missing value leaves its hole empty"
        );
        assert_eq!(fill("{}", &[&1, &2]), "1", "an extra value is dropped");
    }

    #[test]
    fn only_the_spanish_table_carries_a_reply_language_note() {
        assert!(EN_US.reply_language_note.is_none());
        let note = ES_MX.reply_language_note.expect("Spanish asks for Spanish");
        assert!(note.contains("Spanish"), "{note}");
    }

    #[test]
    fn the_about_user_heading_is_named_in_each_language() {
        // The heading is what keeps "likes long walks" from reading as the character's own
        // trait, so an untranslated or empty heading in either table is the bug.
        assert_eq!(EN_US.about_user_heading, "About the user");
        assert_eq!(ES_MX.about_user_heading, "Sobre el usuario");
        for t in [&EN_US, &ES_MX] {
            assert!(
                !t.about_user_heading.trim().is_empty() && !t.about_user_heading.contains("{}"),
                "{:?} heads nothing",
                t.about_user_heading
            );
        }
    }

    #[test]
    fn the_opening_step_title_is_spaced_and_translated() {
        // A block title runs into the border without the padding the other popup titles
        // carry, and an opening step that names itself in English under Spanish is a
        // field a table copied rather than translated.
        for t in [&EN_US, &ES_MX] {
            assert!(
                t.greeting_title.starts_with(' ') && t.greeting_title.ends_with(' '),
                "{:?} touches the border",
                t.greeting_title,
            );
        }
        assert_ne!(
            EN_US.greeting_title, ES_MX.greeting_title,
            "the opening step is named in each language"
        );
    }

    #[test]
    fn the_post_history_section_is_named_in_each_language() {
        assert_ne!(
            EN_US.section_post_history, ES_MX.section_post_history,
            "the post-history heading is translated, not copied",
        );
    }

    #[test]
    fn every_help_section_is_titled_and_holds_rows_of_keys_and_actions() {
        for t in [&EN_US, &ES_MX] {
            assert!(
                !t.help_sections.is_empty(),
                "the help screen needs sections"
            );
            for section in t.help_sections {
                assert!(!section.title.trim().is_empty(), "a section needs a title");
                assert!(
                    !section.rows.is_empty(),
                    "{:?} lists no keys",
                    section.title
                );
                for row in section.rows {
                    assert!(!row.keys.trim().is_empty(), "a row names no key");
                    assert!(
                        !row.action.trim().is_empty(),
                        "{:?} says nothing about what it does",
                        row.keys,
                    );
                }
            }
        }
    }

    #[test]
    fn the_help_tables_keep_the_same_rows_and_translate_their_titles() {
        let shape = |texts: &'static Texts| {
            texts
                .help_sections
                .iter()
                .map(|section| section.rows.len())
                .collect::<Vec<_>>()
        };
        assert_eq!(
            shape(&EN_US),
            shape(&ES_MX),
            "a translation that adds or drops a row has drifted from the other table",
        );
        assert_ne!(
            EN_US.help_sections[0].title, ES_MX.help_sections[0].title,
            "section titles are translated, not copied",
        );
    }

    #[test]
    fn input_ux_strings_exist_in_both_locales() {
        for texts in [&EN_US, &ES_MX] {
            assert!(texts.input_prompt.contains("Ctrl-J"));
            assert!(texts.config_keys_hint.contains("←/→"));
            let help = texts
                .help_sections
                .iter()
                .flat_map(|section| section.rows.iter())
                .map(|row| format!("{} {}", row.keys, row.action))
                .collect::<Vec<_>>()
                .join(" ");
            for needle in [
                "Ctrl-J / Shift-Enter",
                "Left / Right",
                "Paste",
                "Mouse wheel",
                "Backspace",
            ] {
                assert!(help.contains(needle), "missing {needle}");
            }
        }
        assert_ne!(EN_US.input_prompt, ES_MX.input_prompt);
    }

    #[test]
    fn reliability_strings_exist_in_both_locales() {
        for texts in [&EN_US, &ES_MX] {
            for value in [
                texts.notice_finish_length,
                texts.notice_finish_content_filter,
                texts.notice_request_trimmed,
                texts.notice_request_trim_failed,
                texts.config_invalid,
                texts.placeholder_note,
            ] {
                assert!(!value.trim().is_empty(), "a reliability notice is missing");
            }
            assert_eq!(braces(texts.notice_request_trimmed), 1, "omitted count");
            assert_eq!(braces(texts.config_invalid), 2, "field and value");
        }
        assert_ne!(EN_US.config_invalid, ES_MX.config_invalid);
        assert_ne!(
            EN_US.notice_request_trim_failed,
            ES_MX.notice_request_trim_failed
        );

        let english = EN_US
            .help_sections
            .iter()
            .find(|section| section.title == "Reliability")
            .expect("English reliability help");
        let english_actions = english
            .rows
            .iter()
            .map(|row| row.action)
            .collect::<Vec<_>>()
            .join(" ");
        for needle in ["413", "request-only", "actor label"] {
            assert!(english_actions.contains(needle), "missing {needle}");
        }

        let spanish = ES_MX
            .help_sections
            .iter()
            .find(|section| section.title == "Fiabilidad")
            .expect("Spanish reliability help");
        let spanish_actions = spanish
            .rows
            .iter()
            .map(|row| row.action)
            .collect::<Vec<_>>()
            .join(" ");
        for needle in ["413", "solicitud", "etiqueta"] {
            assert!(spanish_actions.contains(needle), "missing {needle}");
        }
    }

    #[test]
    fn protocol_persistence_strings_exist_in_both_locales() {
        // The part labels and the retry/session/export notices are user-visible text; a
        // missing translation is a compile error, but an empty or hole-less one is only
        // caught here, and a hole count that drifts from its call site panics at runtime.
        for texts in [&EN_US, &ES_MX] {
            for value in [
                texts.part_reasoning_label,
                texts.part_tool_call_label,
                texts.notice_part_problem,
                texts.notice_retry_scheduled,
                texts.notice_retry_skipped,
                texts.retry_skip_delay_too_long,
                texts.retry_skip_http_date,
                texts.retry_skip_missing,
                texts.retry_skip_invalid,
                texts.retry_skip_negative,
                texts.export_unlabeled,
                texts.label_session_file,
                texts.label_export_file,
                texts.notice_session_rejected,
                texts.notice_session_write_failed,
                texts.notice_session_path_paused,
                texts.notice_export_unset,
                texts.notice_export_failed,
            ] {
                assert!(
                    !value.trim().is_empty(),
                    "a protocol/persistence string is missing"
                );
            }
            // Every templated notice carries exactly the holes its call site fills.
            assert_eq!(
                braces(texts.notice_part_problem),
                1,
                "part problem names the issue"
            );
            assert_eq!(
                braces(texts.notice_retry_scheduled),
                1,
                "retry names the delay"
            );
            assert_eq!(
                braces(texts.notice_retry_skipped),
                1,
                "skip names the reason"
            );
            assert_eq!(
                braces(texts.notice_session_rejected),
                1,
                "rejected names the reason"
            );
            assert_eq!(
                braces(texts.notice_session_write_failed),
                1,
                "write failure names the reason"
            );
            assert_eq!(
                braces(texts.notice_export_failed),
                1,
                "export failure names the reason"
            );
            // The pause and unset-path notices carry no holes.
            assert_eq!(braces(texts.notice_session_path_paused), 0);
            assert_eq!(braces(texts.notice_export_unset), 0);
        }
        // The two tables must not collapse into one language.
        assert_ne!(EN_US.notice_session_rejected, ES_MX.notice_session_rejected);
        assert_ne!(EN_US.notice_export_unset, ES_MX.notice_export_unset);
        assert_ne!(EN_US.label_session_file, ES_MX.label_session_file);

        // Ctrl-E is a global binding in both tables, beside Ctrl-C and Ctrl-X.
        for (texts, title) in [(&EN_US, "Global"), (&ES_MX, "General")] {
            let help = texts
                .help_sections
                .iter()
                .find(|section| section.title == title)
                .unwrap_or_else(|| panic!("{title} help section"));
            assert!(
                help.rows.iter().any(|row| row.keys == "Ctrl-E"),
                "missing Ctrl-E in {title}"
            );
        }
    }

    #[test]
    fn the_tables_resolve_by_language() {
        // Resolution is pinned by content, not by address: both tables are `const`,
        // and a `const`'s address is not one stable location to compare against.
        assert_eq!(texts(Lang::EnUs).config_title, EN_US.config_title);
        assert_eq!(
            texts(Lang::Auto).config_title,
            EN_US.config_title,
            "a stored auto reads English"
        );
        assert_eq!(texts(Lang::EsMx).config_title, ES_MX.config_title);
        assert_ne!(
            texts(Lang::EsMx).config_title,
            texts(Lang::EnUs).config_title,
            "Spanish resolves to a table of its own"
        );
    }
}
