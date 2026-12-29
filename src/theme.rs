//! The app-wide palette. Named ANSI-16 colors only, and never a background: the
//! terminal owns the background, so this module paints foregrounds and modifiers and
//! leaves every cell's background to the terminal it draws on.

use ratatui::style::{Color, Modifier, Style};

use crate::app::Role;

/// The emphasis every actor label carries, so a turn's author is still identifiable in
/// a terminal that ignores color.
const LABEL: Modifier = Modifier::BOLD;
/// The emphasis that sets the app's own voice — a system notice or a recap — apart
/// from a chat turn.
const QUIET: Modifier = Modifier::BOLD.union(Modifier::ITALIC);

/// The style of a turn's actor-label line.
#[must_use]
pub fn role_label(role: Role) -> Style {
    match role {
        Role::User => Style::new().fg(Color::Cyan).add_modifier(LABEL),
        Role::Agent => Style::new().fg(Color::Green).add_modifier(LABEL),
        Role::System | Role::Summary => Style::new().fg(Color::DarkGray).add_modifier(QUIET),
    }
}

/// The style of a turn's wrapped content lines. A plain chat turn is left unstyled so
/// it inherits the terminal's own text color.
#[must_use]
pub fn role_content(role: Role) -> Style {
    match role {
        Role::User | Role::Agent => Style::new(),
        Role::System => Style::new().fg(Color::DarkGray),
        Role::Summary => Style::new().add_modifier(Modifier::ITALIC),
    }
}

/// The chrome: block borders and the dim, non-conversational text around them.
#[must_use]
pub fn chrome() -> Style {
    Style::new().fg(Color::DarkGray)
}

/// The scrollbar thumb: one step brighter than the chrome, so it reads as the part of
/// the screen that reports where the view sits, still without painting a background.
#[must_use]
pub fn scroll_thumb() -> Style {
    Style::new().fg(Color::Gray)
}

/// The frame of the box a message is composed in, while that box takes keystrokes: the
/// same cyan the user's own actor label wears, so the box that composes their voice is
/// marked with their color. Once a popup owns the keyboard the frame falls back to
/// [`chrome`].
#[must_use]
pub fn input_frame() -> Style {
    Style::new().fg(Color::Cyan)
}
