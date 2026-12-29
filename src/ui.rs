//! Pure rendering: turns [`App`] state into widgets. Reads state, never mutates it.

use std::ops::Range;
use std::path::Path;
use std::time::Instant;

use ratatui::Frame;
use ratatui::buffer::CellDiffOption;
use ratatui::layout::{Alignment, Constraint, Layout, Rect};
use ratatui::style::{Color, Style};
use ratatui::text::{Line, Span, Text};
use ratatui::widgets::{
    Block, BorderType, Clear, Paragraph, Scrollbar, ScrollbarOrientation, ScrollbarState,
};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

use crate::app::{App, CharScreen, CharStep, Part, ReplyPhase, RequestId, Role, TurnPhase};
use crate::character::{Character, expand_macros};
use crate::config::{ConfigScreen, Field, PortraitMode};
use crate::lang::Texts;
use crate::portrait::Portrait;
use crate::theme;

/// Popup size for the configuration screen, borders included: wide enough for the
/// longest label and a value, and tall enough for every field the screen can draw
/// ([`Field::ORDER`]) plus the two border rows. Hiding the "Your name" row takes its
/// line out of the box, so the height is computed from the rows on screen, not this.
const CONFIG_SIZE: (u16, u16) = (72, 12);
/// Display columns the label column takes inside the configuration popup: the longest
/// label either table shows, plus the column of padding each row opens with.
const CONFIG_LABEL_COLUMN: u16 = 22;
/// The inner column the scrollbar owns, reserved even while there is nothing to scroll:
/// a column that appeared only once the history overflowed would re-wrap every turn one
/// character narrower, and it would do it mid-reply.
const SCROLLBAR_COLUMNS: u16 = 1;
/// Width of the card-list popup, borders included: card names are short, so that
/// list keeps a fixed width narrower than the configuration popup's, and its rows
/// are cut to fit. The scenario and opening lists take their width from the area
/// instead — see [`picker_width`].
const CHARACTERS_WIDTH: u16 = 62;
/// The share of the area a popup takes when what it shows is prose rather than a column
/// of short names: the scenario list, the opening list and the persona screen all claim
/// most of the screen and wrap what they show, instead of cutting a sentence at the
/// popup's edge.
const WIDE_POPUP_PERCENT: u16 = 90;
/// The two columns both picker markers occupy, and therefore the indent a wrapped
/// entry's continuation lines carry.
const MARKER_COLUMNS: usize = 2;
/// The two rows a bordered popup spends on its frame.
const POPUP_BORDER_ROWS: u16 = 2;
/// The marker on the picker row whose character is already in play.
const ACTIVE_MARKER: &str = "* ";
/// The column the unmarked rows leave for it.
const INACTIVE_MARKER: &str = "  ";
/// The API key row's mask: a fixed width, so the screen never tells a shoulder-surfer
/// how long the credential is.
const API_KEY_MASK: &str = "********";

/// Render the scrollable chat history, the input line, and the metrics footer into
/// the current frame, with the configuration popup on top when it is open. `now` is
/// a parameter rather than a clock read, so rendering stays a pure function of its
/// inputs.
pub fn render(app: &App, frame: &mut Frame, now: Instant) {
    let input_rows = input_height(app, frame.area().width);
    let [history_area, input_area, footer_area] = Layout::vertical([
        Constraint::Min(0),
        Constraint::Length(input_rows),
        Constraint::Length(1),
    ])
    .areas(frame.area());

    let texts = app.texts();
    render_history(app, frame, history_area);
    render_input(app, frame, input_area, texts);
    render_footer(app, frame, footer_area, now, texts);
    if let Some(screen) = app.config_screen() {
        render_config(frame, screen, texts, history_area);
    }
    if app.char_screen().is_some() {
        render_characters(frame, app, texts, history_area);
    }
    if app.persona_screen().is_some() {
        render_persona(frame, app, texts, history_area);
    }
    if app.help_screen().is_some() {
        render_help(frame, app, texts, history_area);
    }
}

fn render_history(app: &App, frame: &mut Frame, area: Rect) {
    let block = Block::bordered()
        .border_style(theme::chrome())
        .title(Line::from(Span::styled("d-persona", Style::new().bold())));
    let inner = block.inner(area);
    let bar = scrollbar_column(inner);
    let width = usize::from(inner.width - bar.width);
    let height = usize::from(inner.height);

    // Pre-wrap the text so the scroll offset is exact. ratatui's own
    // `Paragraph::line_count` is gated behind an unstable feature, so the wrapped
    // line count is computed here instead. Measured: that wrap is the whole cost of
    // a render (167us for 200 turns, and cloning the visible window below moves it by
    // nothing), so the way to make a long history cheap is to wrap less of it, not to
    // shave these allocations.
    let lines = history_lines(app, width);
    let window = visible_window(lines.len(), height, app.scrollback());
    // Slice the window out instead of scrolling the Paragraph: its offset is a u16,
    // which would put the start of a history longer than that out of reach.
    let paragraph = Paragraph::new(Text::from(lines[window.clone()].to_vec())).block(block);
    frame.render_widget(paragraph, area);

    // The portrait is laid down after the text and before the bar: it paints only the
    // cells the text left blank, and the thumb still wins over it, because the bar
    // reports where the view is and a watermark must never hide that.
    if let Some(portrait) = app.persona_portrait() {
        render_portrait(
            frame,
            portrait,
            text_column(inner, bar.width),
            app.config().portrait,
            PortraitAnchor::Right,
        );
    }

    // The user's own picture, on the left, painted second: `render_portrait` touches
    // only cells still blank, so wherever the two overlap the character's glyph is
    // already in the cell and this pass skips it. That draw order is the whole priority
    // rule — no arbitration, no reserved columns, and the text wraps at the same width
    // either way.
    if let Some(portrait) = app.self_portrait() {
        render_portrait(
            frame,
            portrait,
            left_band(text_column(inner, bar.width)),
            app.config().portrait,
            PortraitAnchor::Left,
        );
    }

    // The bar is derived from the window just sliced, never stored, so it cannot drift
    // from it. A resize re-derives both: that is why the bar needs no state of its own.
    if let Some(mut state) = scrollbar_state(lines.len(), window.start, height) {
        frame.render_stateful_widget(scrollbar(), bar, &mut state);
    }
}

/// Which edge of the area a portrait closes on: the character's on the right, the
/// user's own on the left, both on the area's bottom so the two read as one scene rather
/// than two stickers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PortraitAnchor {
    Left,
    Right,
}

/// The left band of the history's text column: half its width, so the user's picture
/// sits opposite the character's without either reaching the middle. A band too narrow
/// for even one cell of the art asks for no picture at all, which is what leaves the
/// whole column to the character on a small window.
#[must_use]
fn left_band(text: Rect) -> Rect {
    Rect {
        width: text.width / 2,
        ..text
    }
}

/// Paint one watermark into the area `text`, closing on `anchor`'s edge: behind the
/// words, under the scrollbar, and never over a border, the input line, or the footer.
///
/// The block sits on `anchor`'s side of the area's bottom edge and is sized by
/// [`Portrait::fit_cells`], so it keeps the art's own ratio at every shape of window
/// and re-fits on a resize for free — the fit is a function of the area, and this
/// module already gets a new one every frame. Only cells the area left blank are
/// touched: the picture is a watermark, and a glyph laid over a letter would be the
/// portrait editing the conversation. That same rule settles two portraits at once — a
/// cell already wearing the character's glyph is not blank, so the pass for the user's
/// own picture cannot take it, which is why the character is painted first.
/// `mode` chooses the reduction the cells carry — braille dots by default, the older
/// block glyphs, or nothing at all.
fn render_portrait(
    frame: &mut Frame,
    portrait: &Portrait,
    text: Rect,
    mode: PortraitMode,
    anchor: PortraitAnchor,
) {
    if mode == PortraitMode::Off {
        return;
    }
    let Some((cells_w, cells_h)) = portrait.fit_cells(text) else {
        return;
    };
    let origin_x = match anchor {
        PortraitAnchor::Right => text.right().saturating_sub(cells_w),
        PortraitAnchor::Left => text.x,
    };
    let origin_y = text.bottom().saturating_sub(cells_h);
    // The chrome's own dim: the watermark is chrome, not conversation. Braille carries
    // its depth in how many dots it lights, the blocks in how much of the cell they
    // fill; neither asks `theme` for a background, which it never paints.
    let style = theme::chrome();
    let (left, top) = (u32::from(origin_x), u32::from(origin_y));
    let (wide, tall) = (u32::from(cells_w), u32::from(cells_h));
    let glyph_at = |cell_x: u32, cell_y: u32| match mode {
        PortraitMode::Braille => portrait.braille_at(cell_x, cell_y, left, top, wide, tall),
        PortraitMode::Blocks => portrait.glyph_at(cell_x, cell_y, left, top, wide, tall),
        PortraitMode::Off => None,
    };
    let buffer = frame.buffer_mut();
    for row in 0..cells_h {
        for column in 0..cells_w {
            let Some(glyph) = glyph_at(
                u32::from(origin_x) + u32::from(column),
                u32::from(origin_y) + u32::from(row),
            ) else {
                continue;
            };
            let x = origin_x + column;
            // A wide character's second half is cleared back to a blank cell, so the
            // buffer cannot tell it apart from an empty one; the glyph to its left can.
            // Painting into that half would put a block beside the character it belongs
            // to, so the column before this one is consulted as well.
            let covered =
                x > text.x && UnicodeWidthStr::width(buffer[(x - 1, origin_y + row)].symbol()) > 1;
            let cell = &mut buffer[(x, origin_y + row)];
            // Blank cells only, and never one a widget marked as covered.
            if covered || cell.diff_option == CellDiffOption::Skip || cell.symbol() != " " {
                continue;
            }
            cell.set_char(glyph);
            cell.set_style(style);
        }
    }
}

/// The area the history's words get: the block's inner area less the column the bar
/// keeps, which is the same `width` the text was wrapped at. The portrait fits to this,
/// so it can never stand under the thumb.
#[must_use]
fn text_column(inner: Rect, bar_width: u16) -> Rect {
    Rect::new(inner.x, inner.y, inner.width - bar_width, inner.height)
}

/// The half-open range of `total` lines that a viewport `height` lines tall shows when
/// pulled `scrollback` lines up from the bottom.
#[must_use]
fn visible_window(total: usize, height: usize, scrollback: usize) -> Range<usize> {
    let start = total.saturating_sub(height).saturating_sub(scrollback);
    start..start.saturating_add(height).min(total)
}

/// The column `inner` gives the bar: its last one, so the bar sits inside the block's
/// border rather than over it, and never over the text. An inner area too narrow to spare
/// a column gets no bar at all.
#[must_use]
fn scrollbar_column(inner: Rect) -> Rect {
    if inner.width <= SCROLLBAR_COLUMNS {
        return Rect::ZERO;
    }
    Rect::new(
        inner.right() - SCROLLBAR_COLUMNS,
        inner.y,
        SCROLLBAR_COLUMNS,
        inner.height,
    )
}

/// The bar's geometry, `None` while the `height`-line viewport already holds all `total`
/// wrapped lines — nothing to scroll is nothing to mark. `first` is the visible window's
/// first line.
///
/// ratatui ends the thumb's travel at `content_length - 1`, so the count it wants is the
/// places the viewport can start, not the lines: that is what puts the thumb on the
/// track's last row exactly when the view is pinned to the newest line.
#[must_use]
fn scrollbar_state(total: usize, first: usize, height: usize) -> Option<ScrollbarState> {
    if height == 0 || total <= height {
        return None;
    }
    Some(
        ScrollbarState::new(total.saturating_sub(height).saturating_add(1))
            .position(first)
            .viewport_content_length(height),
    )
}

/// The bar as a thumb and nothing else. Dropping the arrow heads also hands the thumb the
/// column's full height; a `None` track symbol makes ratatui skip those cells, so the
/// reserved column stays empty and only the thumb paints over it.
#[must_use]
fn scrollbar() -> Scrollbar<'static> {
    Scrollbar::new(ScrollbarOrientation::VerticalRight)
        .begin_symbol(None)
        .end_symbol(None)
        .track_symbol(None)
        .thumb_style(theme::scroll_thumb())
}

/// One hard-wrapped composer line, retaining its byte range in the original input.
/// The range lets the renderer put the caret on the correct visual row without
/// splitting a UTF-8 scalar or losing a pasted newline.
struct InputLine {
    text: String,
    start: usize,
    end: usize,
}

/// Wrap composer text at display-column boundaries. Unlike the history's word
/// wrapper, this preserves every typed or pasted character, including spaces and
/// blank logical lines. A wide scalar is allowed to occupy its own over-wide cell
/// when the viewport is only one column wide, matching the history wrapper.
fn input_lines(text: &str, width: usize) -> Vec<InputLine> {
    let width = width.max(1);
    let mut lines = Vec::new();
    let mut start = 0;
    let mut columns = 0;
    for (index, ch) in text.char_indices() {
        if ch == '\n' {
            lines.push(InputLine {
                text: text[start..index].to_string(),
                start,
                end: index,
            });
            start = index + 1;
            columns = 0;
            continue;
        }
        let char_width = ch.width().unwrap_or(0);
        if columns > 0 && columns + char_width > width {
            lines.push(InputLine {
                text: text[start..index].to_string(),
                start,
                end: index,
            });
            start = index;
            columns = 0;
        }
        columns += char_width;
    }
    lines.push(InputLine {
        text: text[start..].to_string(),
        start,
        end: text.len(),
    });
    lines
}

/// Total bordered composer height: one inner row minimum, six maximum. Empty and
/// single-line input therefore retain the original three-row frame.
pub(crate) fn input_height(app: &App, width: u16) -> u16 {
    let lines = input_lines(&app.input, usize::from(width.saturating_sub(2)));
    (lines.len().clamp(1, 6) as u16) + 2
}

/// Locate the caret as `(visual row, display column)` in the wrapped input.
fn input_cursor(input: &str, lines: &[InputLine], caret: usize) -> (usize, usize) {
    let caret = caret.min(input.len());
    let mut row = 0;
    for (index, line) in lines.iter().enumerate() {
        if caret < line.start {
            break;
        }
        row = index;
    }
    let line = &lines[row];
    let end = caret.max(line.start).min(line.end);
    (row, input[line.start..end].width())
}

/// A deterministic window that keeps the caret row visible. Once the composer is
/// taller than its viewport, the window follows the caret rather than hiding it.
fn input_window(total: usize, height: usize, caret_row: usize) -> Range<usize> {
    if height == 0 {
        return 0..0;
    }
    let start = caret_row
        .saturating_sub(height - 1)
        .min(total.saturating_sub(height));
    start..(start + height).min(total)
}

fn render_input(app: &App, frame: &mut Frame, area: Rect, texts: &Texts) {
    let block = Block::bordered()
        .border_type(BorderType::Rounded)
        .border_style(input_frame_style(app))
        .title(Line::from(input_title(app, texts)))
        .title_bottom(texts.esc_clears_input);
    let inner = block.inner(area);
    let lines = input_lines(&app.input, usize::from(inner.width));
    let (caret_row, caret_column) = input_cursor(&app.input, &lines, app.input_caret());
    let window = input_window(lines.len(), usize::from(inner.height), caret_row);
    let visible = lines[window.clone()]
        .iter()
        .map(|line| Line::from(line.text.clone()))
        .collect::<Vec<_>>();
    let paragraph = Paragraph::new(Text::from(visible)).block(block);
    frame.render_widget(paragraph, area);

    // While a popup owns the keyboard the caret belongs to neither the input nor it.
    if inner.width > 0 && inner.height > 0 && input_owns_caret(app) {
        let visible_row = caret_row.saturating_sub(window.start);
        let x = inner
            .x
            .saturating_add(caret_column.min(usize::from(inner.width - 1)) as u16)
            .min(inner.right() - 1);
        let y = inner.y.saturating_add(visible_row as u16);
        frame.set_cursor_position((x, y));
    }
}

/// Whether the input line owns the caret. A popup that takes the keyboard leaves the
/// input nothing to type into, so a caret there would be a lie.
#[must_use]
fn input_owns_caret(app: &App) -> bool {
    app.config_screen().is_none()
        && app.char_screen().is_none()
        && app.persona_screen().is_none()
        && app.help_screen().is_none()
}

/// The frame the input box wears: the accent while it takes keystrokes, the ordinary
/// chrome from the moment a popup takes the keyboard away.
#[must_use]
fn input_frame_style(app: &App) -> Style {
    if input_owns_caret(app) {
        theme::input_frame()
    } else {
        theme::chrome()
    }
}

/// The input block's title as spans, so the prompt, the in-flight marker, and the
/// budget readout each carry their own color.
#[must_use]
fn input_title(app: &App, texts: &Texts) -> Vec<Span<'static>> {
    let mut spans = vec![Span::styled(texts.input_prompt, theme::chrome())];
    if let Some(phase) = app.reply_phase() {
        spans.push(Span::styled(" · ", theme::chrome()));
        spans.push(Span::styled(
            match phase {
                ReplyPhase::Waiting => texts.waiting,
                ReplyPhase::Streaming => texts.streaming,
            },
            Style::new().fg(Color::Yellow),
        ));
    }
    if let Some(limit) = app.effective_limit() {
        spans.push(Span::styled(
            format!(" · {}", budget_readout(app, limit)),
            theme::chrome(),
        ));
    }
    spans
}

/// Select a horizontal window containing a single-line value's caret. The window
/// starts at a UTF-8 boundary and never wraps the value onto another row. Wide
/// scalars are kept whole, even when they occupy one column more than the viewport.
fn value_window(value: &str, caret: usize, capacity: usize) -> (String, usize) {
    if capacity == 0 {
        return (String::new(), 0);
    }
    let caret = crate::config::caret_boundary(value, caret);
    let caret_column = value[..caret].width();
    let total_width = value.width();
    if total_width <= capacity {
        return (value.to_string(), caret_column.min(capacity - 1));
    }

    // Keep the insertion point in the last visible column when possible. Clamp the
    // start at the tail so a caret at the end still sees the final full window.
    let requested_start = caret_column
        .saturating_sub(capacity - 1)
        .min(total_width.saturating_sub(capacity));
    let mut start = value.len();
    let mut column = 0;
    for (index, ch) in value.char_indices() {
        if column >= requested_start {
            start = index;
            break;
        }
        column += ch.width().unwrap_or(0);
    }
    // A requested offset inside the final wide scalar has no following boundary.
    // Include that scalar whole rather than returning an empty or split window.
    if start == value.len() && caret == value.len() && !value.is_empty() {
        start = crate::config::previous_char_boundary(value, caret);
    }
    if start > caret {
        start = caret;
    }

    let mut end = start;
    let mut columns = 0;
    for (offset, ch) in value[start..].char_indices() {
        let width = ch.width().unwrap_or(0);
        if end > start && columns + width > capacity {
            break;
        }
        columns += width;
        end = start + offset + ch.len_utf8();
    }
    if end < caret {
        end = caret;
    }
    let shown_caret = value[start..caret].width().min(capacity - 1);
    (value[start..end].to_string(), shown_caret)
}

/// The selected F2 value as it should appear, plus its caret column. API keys keep
/// the fixed mask and a fixed caret: mapping the real caret onto the mask would
/// reveal the secret's length through the cursor position.
fn config_value_view(field: Field, value: &str, caret: usize, capacity: usize) -> (String, usize) {
    if field == Field::ApiKey && !value.is_empty() {
        value_window(API_KEY_MASK, API_KEY_MASK.len(), capacity)
    } else {
        value_window(value, caret, capacity)
    }
}

/// The configuration screen as editable rows, the selected row reversed, and the keys
/// that move between and commit them. It is a popup over the history, so the
/// conversation stays visible behind it and the footer keeps its readouts.
fn render_config(frame: &mut Frame, screen: &ConfigScreen, texts: &Texts, area: Rect) {
    let (width, _) = CONFIG_SIZE;
    let rows = screen.visible_fields();
    // One row per field drawn, plus the frame: a row the screen hides leaves no gap
    // behind, the box simply closes one line earlier.
    let height = u16::try_from(rows.len())
        .unwrap_or(CONFIG_SIZE.1 - POPUP_BORDER_ROWS)
        .saturating_add(POPUP_BORDER_ROWS);
    let popup = popup_rect(area, width, height);
    frame.render_widget(Clear, popup);

    let bottom_title = match screen.error() {
        Some(error) => Line::from(Span::styled(
            error.message(texts),
            Style::new().fg(Color::Red),
        )),
        None => Line::from(texts.config_keys_hint),
    };
    let block = Block::bordered()
        .border_style(theme::chrome())
        .title(Line::from(Span::styled(
            texts.config_title,
            Style::new().bold(),
        )))
        .title_bottom(bottom_title);
    let inner = block.inner(popup);
    let value_x = inner.x.saturating_add(1 + CONFIG_LABEL_COLUMN);
    let value_capacity = usize::from(inner.width.saturating_sub(1 + CONFIG_LABEL_COLUMN));
    let selected = screen.selected();
    let selected_row = rows
        .iter()
        .position(|(index, _)| *index == selected)
        .unwrap_or(0);
    let visible = row_window(rows.len(), usize::from(inner.height), selected_row);
    let selected_field = Field::ORDER[selected];
    let (selected_shown, selected_caret) = config_value_view(
        selected_field,
        screen.value(selected),
        screen.caret(selected),
        value_capacity,
    );
    // Reversed patches over the dim label color instead of replacing it, so the
    // selected row's label stays readable.
    let selected_style = theme::chrome().reversed();
    let lines: Vec<Line<'static>> = rows[visible.clone()]
        .iter()
        .map(|(index, field)| {
            let style = if *index == selected {
                selected_style
            } else {
                Style::new()
            };
            let label = format!(
                "{:<width$}",
                field.label(texts),
                width = usize::from(CONFIG_LABEL_COLUMN)
            );
            let shown = if *index == selected {
                selected_shown.clone()
            } else {
                masked_value(*field, screen.value(*index))
            };
            Line::from(vec![
                Span::styled(format!(" {label}"), theme::chrome()),
                Span::raw(shown),
            ])
            .style(style)
        })
        .collect();
    frame.render_widget(Paragraph::new(lines).block(block), popup);

    if inner.width > 0 && inner.height > 0 {
        let x = value_x
            .saturating_add(selected_caret as u16)
            .min(inner.right() - 1);
        // The caret's row is its position inside the window just drawn, so a scrolled
        // list keeps it on a real row rather than past the popup's border.
        let row_in_window = selected_row.saturating_sub(visible.start);
        let y = inner
            .y
            .saturating_add(u16::try_from(row_in_window).unwrap_or(inner.height - 1))
            .min(inner.bottom().saturating_sub(1));
        frame.set_cursor_position((x, y));
    }
}

/// How a row's value is shown: the API key is masked so opening the screen does not
/// put the credential on display; every other row shows its editable text. The mask is
/// a fixed width, so the row never reveals how long the secret is.
#[must_use]
fn masked_value(field: Field, value: &str) -> String {
    if field == Field::ApiKey && !value.is_empty() {
        API_KEY_MASK.to_string()
    } else {
        value.to_string()
    }
}

/// The character screen: the cards on disk with `(none)` on top, the scenarios of the
/// card chosen from them with `(none)` on top, or that card's openings — its own first
/// message when it writes one, then its alternates — with no way-out row, since Left
/// already leaves that step. The selected entry is reversed across every line it
/// occupies, the card in play carries a `*`, and the popup grows with the list while
/// its display lines window around the caret — so a directory of fifty cards still
/// fits on screen. A scenario and an opening are both sentences, so either list
/// spreads to [`wide_popup_width`] of the area and wraps each entry onto
/// marker-indented lines instead of cutting it. It is a picker, not a text field, so
/// it claims no caret of its own.
///
/// Its list never holds the Me card: [`scan_characters`](crate::character::scan_characters)
/// partitions that one into `self_card` before the caller hands the list here, so no
/// step of this screen can offer the user himself as a character to talk to.
fn render_characters(frame: &mut Frame, app: &App, texts: &Texts, area: Rect) {
    let Some(screen) = app.char_screen() else {
        return;
    };
    let rows = character_rows(screen, app.character_path(), texts, app.user_name());
    let width = picker_width(screen.step(), area);
    // The wrap happens at the popup's inner width, so the entries must be wrapped
    // before the height is known: the popup grows to hold every display line, not
    // just one per entry.
    let inner_width = usize::from(width.saturating_sub(POPUP_BORDER_ROWS)).max(1);
    let entries = picker_entries(&rows, screen.step(), inner_width);
    // Every display line tagged with the entry it belongs to: the selection style
    // belongs to the entry, so all of an entry's lines reverse together, and the
    // caret's row is the first line of the selected entry.
    let lines: Vec<(usize, &str)> = entries
        .iter()
        .enumerate()
        .flat_map(|(entry, lines)| lines.iter().map(move |line| (entry, line.as_str())))
        .collect();
    let caret_line = entries[..screen.selected()].iter().map(Vec::len).sum();
    let height = u16::try_from(lines.len())
        .unwrap_or(u16::MAX)
        .saturating_add(POPUP_BORDER_ROWS);
    let popup = popup_rect(area, width, height);
    frame.render_widget(Clear, popup);

    let block = Block::bordered()
        .border_style(theme::chrome())
        .title(Line::from(Span::styled(
            match screen.step() {
                CharStep::Characters => texts.characters_title,
                CharStep::Scenario => texts.scenario_title,
                CharStep::Greeting => texts.greeting_title,
            },
            Style::new().bold(),
        )))
        .title_bottom(match screen.step() {
            CharStep::Characters => texts.characters_keys_hint,
            // The opening step asks for the same keys the scenario step asks for, so it
            // reuses that hint rather than adding a string to translate twice.
            CharStep::Scenario | CharStep::Greeting => texts.scenario_keys_hint,
        });
    let inner = block.inner(popup);
    let shown = row_window(lines.len(), usize::from(inner.height), caret_line);
    let selected_style = theme::chrome().reversed();
    let visible: Vec<Line<'static>> = lines[shown.clone()]
        .iter()
        .map(|(entry, text)| {
            let style = if *entry == screen.selected() {
                selected_style
            } else {
                Style::new()
            };
            Line::from(Span::raw((*text).to_string())).style(style)
        })
        .collect();
    frame.render_widget(Paragraph::new(visible).block(block), popup);
}

/// The popup's width for the step in view: the card list keeps the configuration
/// popup's fixed width — names are short — while the scenario and opening lists spread
/// to [`wide_popup_width`], never exceeding what the area shows.
#[must_use]
fn picker_width(step: CharStep, area: Rect) -> u16 {
    match step {
        CharStep::Characters => CHARACTERS_WIDTH.min(area.width),
        CharStep::Scenario | CharStep::Greeting => wide_popup_width(area),
    }
}

/// [`WIDE_POPUP_PERCENT`]% of `area`'s columns: at least one where the area has any, and
/// never more than the area holds.
#[must_use]
fn wide_popup_width(area: Rect) -> u16 {
    let share = u32::from(area.width) * u32::from(WIDE_POPUP_PERCENT) / 100;
    u16::try_from(share)
        .unwrap_or(area.width)
        .max(1)
        .min(area.width)
}

/// The picker's rows as display entries: each entry is the display lines it occupies
/// at `inner_width` columns. A scenario or an opening wraps onto marker-indented lines
/// so the whole sentence is readable; a card name stays one line, cut to fit.
#[must_use]
fn picker_entries(rows: &[String], step: CharStep, inner_width: usize) -> Vec<Vec<String>> {
    match step {
        CharStep::Characters => rows
            .iter()
            .map(|row| vec![fit_to_width(row, inner_width)])
            .collect(),
        CharStep::Scenario | CharStep::Greeting => rows
            .iter()
            .map(|row| wrap_entry(row, inner_width))
            .collect(),
    }
}

/// One entry as its display lines at `inner_width` columns. The marker is not part of
/// what wraps: it is re-attached to every line the wrap produces, so continuation
/// lines hang under the entry's text instead of under the marker. Rows come from
/// [`character_rows`], which leads every entry with a two-column marker.
#[must_use]
fn wrap_entry(row: &str, inner_width: usize) -> Vec<String> {
    let (marker, body) = row.split_at(MARKER_COLUMNS);
    wrap_to_width(body, inner_width.saturating_sub(MARKER_COLUMNS).max(1))
        .into_iter()
        .map(|line| format!("{marker}{line}"))
        .collect()
}

/// The picker's rows as text, in the order the caret walks them: the way out of the
/// step first and then the entries, each marked if it is already in play, on the two
/// lists that have a way out; on the opening step the entries alone, since an opening
/// is chosen or Left is pressed and there is nothing to opt out of mid-list.
#[must_use]
fn character_rows(
    screen: &CharScreen,
    active: Option<&Path>,
    texts: &Texts,
    user_name: &str,
) -> Vec<String> {
    match screen.step() {
        CharStep::Characters => {
            let mut rows = vec![format!("{INACTIVE_MARKER}{}", texts.none_row)];
            rows.extend(screen.characters().iter().map(|card| {
                let marker = if Some(card.path.as_path()) == active {
                    ACTIVE_MARKER
                } else {
                    INACTIVE_MARKER
                };
                format!("{marker}{}", card.name)
            }));
            rows
        }
        CharStep::Scenario => {
            // `(none)` rather than a `(default)` label: the card's own scenario text is
            // one of the rows under it, and a label standing for it kept that text out
            // of the prompt.
            let name = screen.chosen_card().map_or("", |card| card.name.as_str());
            let mut rows = vec![format!("{INACTIVE_MARKER}{}", texts.none_row)];
            rows.extend(screen.scenarios().iter().map(|scenario| {
                format!(
                    "{INACTIVE_MARKER}{}",
                    expand_macros(scenario, name, user_name)
                )
            }));
            rows
        }
        CharStep::Greeting => {
            // An opening is a message the character would say, so it gets no marker of
            // its own: unlike a scenario, no opening is ever already in play while the
            // step is open — the one in play belongs to a conversation this choice ends.
            // The card's own opening is a row like any other, showing the text it
            // commits, so the list says what it offers.
            let name = screen.chosen_card().map_or("", |card| card.name.as_str());
            screen
                .openings()
                .iter()
                .map(|opening| {
                    format!(
                        "{INACTIVE_MARKER}{}",
                        expand_macros(opening, name, user_name)
                    )
                })
                .collect()
        }
    }
}

/// The half-open range of `total` display lines a popup `height` lines tall shows
/// while keeping the caret's line inside it: the window slides to the caret, then
/// clamps to the ends.
#[must_use]
fn row_window(total: usize, height: usize, selected: usize) -> Range<usize> {
    if height == 0 {
        return 0..0;
    }
    let start = selected
        .saturating_sub(height - 1)
        .min(total.saturating_sub(height));
    start..(start + height).min(total)
}

/// The first `width` display columns of `text`. Card names get one line each, so an
/// over-long name is cut; scenarios and openings wrap instead — see [`wrap_entry`].
#[must_use]
fn fit_to_width(text: &str, width: usize) -> String {
    let mut fitted = String::new();
    let mut used = 0usize;
    for c in text.chars() {
        let taken = c.width().unwrap_or(0);
        if used + taken > width {
            break;
        }
        fitted.push(c);
        used += taken;
    }
    fitted
}

/// Center a `width` by `height` popup in `area`, clamped to what `area` can show.
#[must_use]
fn popup_rect(area: Rect, width: u16, height: u16) -> Rect {
    let width = width.min(area.width);
    let height = height.min(area.height);
    Rect::new(
        area.x + (area.width - width) / 2,
        area.y + (area.height - height) / 2,
        width,
        height,
    )
}

/// The character in play, in full: the F4 screen. It takes [`wide_popup_width`] of the
/// area because a card's text is prose, and it grows to that content but never past the
/// area — so a card taller than the screen scrolls with the keys its bottom title names,
/// and a shorter one simply ends. It shows what the last F3 choice committed and offers
/// no choice of its own, so it claims no caret. With no character in play there is
/// nothing to show, and the key that would open it is not offered either.
fn render_persona(frame: &mut Frame, app: &App, texts: &Texts, area: Rect) {
    let (Some(screen), Some(card)) = (app.persona_screen(), app.persona_card()) else {
        return;
    };
    let width = wide_popup_width(area);
    // The wrap sets the height, so the content is laid out before the popup is sized:
    // the box is as tall as its display lines, not as tall as its sections.
    let inner_width = usize::from(width.saturating_sub(POPUP_BORDER_ROWS)).max(1);
    let lines = persona_lines(
        card,
        app.persona_scenario(),
        texts,
        inner_width,
        app.user_name(),
    );
    let height = u16::try_from(lines.len())
        .unwrap_or(u16::MAX)
        .saturating_add(POPUP_BORDER_ROWS)
        .min(area.height);
    let popup = popup_rect(area, width, height);
    frame.render_widget(Clear, popup);

    let block = Block::bordered()
        .border_style(theme::chrome())
        .title(Line::from(Span::styled(
            texts.persona_title,
            Style::new().bold(),
        )))
        .title_bottom(texts.persona_keys_hint);
    let inner = block.inner(popup);
    let shown = scroll_window(lines.len(), usize::from(inner.height), screen.offset());
    frame.render_widget(Paragraph::new(lines[shown].to_vec()).block(block), popup);
}

/// The key reference: the F1 screen. It takes [`wide_popup_width`] of the area, because
/// its actions are sentences, and it grows to that content but never past the area — so a
/// table taller than the screen scrolls with the keys its bottom title names. It reads
/// only the static table, so it offers no choice and changes nothing.
fn render_help(frame: &mut Frame, app: &App, texts: &Texts, area: Rect) {
    let Some(screen) = app.help_screen() else {
        return;
    };
    let width = wide_popup_width(area);
    let inner_width = usize::from(width.saturating_sub(POPUP_BORDER_ROWS)).max(1);
    let lines = help_lines(texts, inner_width);
    let height = u16::try_from(lines.len())
        .unwrap_or(u16::MAX)
        .saturating_add(POPUP_BORDER_ROWS)
        .min(area.height);
    let popup = popup_rect(area, width, height);
    frame.render_widget(Clear, popup);

    let block = Block::bordered()
        .border_style(theme::chrome())
        .title(Line::from(Span::styled(
            texts.help_title,
            Style::new().bold(),
        )))
        .title_bottom(texts.help_keys_hint);
    let inner = block.inner(popup);
    let shown = scroll_window(lines.len(), usize::from(inner.height), screen.offset());
    frame.render_widget(Paragraph::new(lines[shown].to_vec()).block(block), popup);
}

/// The help screen's display lines at `width` columns: each section's title in bold, then
/// one entry per key with its action wrapped in a column of its own, the key column sized
/// to the widest key in the table so the actions line up under each other. A blank line
/// separates sections.
#[must_use]
fn help_lines(texts: &Texts, width: usize) -> Vec<Line<'static>> {
    let key_column = texts
        .help_sections
        .iter()
        .flat_map(|section| section.rows.iter())
        .map(|row| row.keys.width())
        .max()
        .unwrap_or(0);
    let action_width = width.saturating_sub(key_column + 2).max(1);
    let indent = " ".repeat(key_column + 2);
    let mut lines = Vec::new();
    for (index, section) in texts.help_sections.iter().enumerate() {
        if index > 0 {
            lines.push(Line::default());
        }
        lines.push(Line::from(Span::styled(section.title, Style::new().bold())));
        for row in section.rows {
            let mut wrapped = wrap_to_width(row.action, action_width).into_iter();
            let first = wrapped.next().unwrap_or_default();
            lines.push(Line::from(format!(
                "{:<key_column$}  {first}",
                row.keys,
                key_column = key_column
            )));
            for continuation in wrapped {
                lines.push(Line::from(format!("{indent}{continuation}")));
            }
        }
    }
    lines
}

/// One block of the persona screen: a section's label and the display lines under it,
/// already wrapped to the popup's width.
struct PersonaSection {
    label: &'static str,
    body: Vec<String>,
}

/// What the persona screen shows, in the order it shows it: the card's name, its
/// description, its personality, the scenario in play, every scenario the card offers,
/// its notes, its post-history instructions, and the file it was read from. A blank card
/// field contributes no section, so a sparse card is a short screen and a `.md` persona,
/// whose whole body is its description, is one paragraph.
#[must_use]
fn persona_sections(
    card: &Character,
    scenario: Option<&str>,
    texts: &Texts,
    width: usize,
    user_name: &str,
) -> Vec<PersonaSection> {
    let char_name = card.name.as_str();
    let expand = |text: &str| expand_macros(text, char_name, user_name);
    let mut sections = vec![PersonaSection {
        label: texts.section_character,
        body: wrap_to_width(&card.name, width),
    }];
    sections.extend(filled_section(
        texts.section_description,
        &expand(&card.description),
        width,
    ));
    sections.extend(filled_section(
        texts.section_personality,
        &expand(&card.personality),
        width,
    ));
    sections.extend(filled_section(
        texts.section_scenario,
        &expand(scenario.unwrap_or("")),
        width,
    ));
    if !card.scenarios.is_empty() {
        sections.push(PersonaSection {
            label: texts.section_scenarios,
            body: card
                .scenarios
                .iter()
                .flat_map(|listed| {
                    let marker = if Some(listed.as_str()) == scenario {
                        ACTIVE_MARKER
                    } else {
                        INACTIVE_MARKER
                    };
                    // The list keeps the picker's hanging indent, and wraps here rather
                    // than at the display: a scenario that wrapped onto an unindented line
                    // would read as two entries, and the mark saying which one is in play
                    // would end up on neither.
                    wrap_entry(&format!("{marker}{}", expand(listed)), width)
                })
                .collect(),
        });
    }
    sections.extend(filled_section(
        texts.section_notes,
        &expand(&card.system_notes),
        width,
    ));
    sections.extend(filled_section(
        texts.section_post_history,
        &expand(&card.post_history),
        width,
    ));
    sections.extend(filled_section(
        texts.section_file,
        &card.path.display().to_string(),
        width,
    ));
    sections
}

/// A persona section for a card field that holds something: its text wrapped to `width`,
/// and no section at all for a blank field, which is what keeps an empty heading off a
/// sparse card.
#[must_use]
fn filled_section(label: &'static str, field: &str, width: usize) -> Option<PersonaSection> {
    (!field.trim().is_empty()).then(|| PersonaSection {
        label,
        body: wrap_to_width(field, width),
    })
}

/// The persona screen's display lines at `width` columns: each section is its label over
/// its body, with a blank line between sections.
#[must_use]
fn persona_lines(
    card: &Character,
    scenario: Option<&str>,
    texts: &Texts,
    width: usize,
    user_name: &str,
) -> Vec<Line<'static>> {
    let mut lines = Vec::new();
    for section in persona_sections(card, scenario, texts, width, user_name) {
        push_block(
            &mut lines,
            section.label,
            theme::chrome(),
            &section.body,
            Style::new(),
        );
    }
    lines
}

/// The half-open range of a scrolling screen's `total` display lines that a popup `height`
/// lines tall shows when scrolled `offset` lines down from the first: the offset clamps at
/// both ends, so the first line is never scrolled past and the last line is always
/// reachable however far the counter went.
#[must_use]
fn scroll_window(total: usize, height: usize, offset: usize) -> Range<usize> {
    if height == 0 {
        return 0..0;
    }
    let start = offset.min(total.saturating_sub(height));
    start..(start + height).min(total)
}

fn render_footer(app: &App, frame: &mut Frame, area: Rect, now: Instant, texts: &Texts) {
    let line = footer_with_hint(app, usize::from(area.width), now, texts);
    frame.render_widget(Paragraph::new(line.alignment(Alignment::Right)), area);
}

/// The token readout: what the next request is expected to cost. The endpoint's own
/// measurement leads once there is one, and `~` marks the figure for as long as anything
/// added since that measurement is still the chars/4 estimate.
fn budget_readout(app: &App, limit: usize) -> String {
    let (cost, measured) = app.budget_tokens();
    if measured {
        format!("{cost}/{limit} tok")
    } else {
        format!("~{cost}/{limit} tok")
    }
}

/// Tokens/second to one decimal place; `N/A` when there is nothing to show yet.
fn tps_readout(value: Option<f64>) -> String {
    match value {
        Some(value) => format!("{value:.1} tok/s"),
        None => "N/A".to_string(),
    }
}

/// Prompt-cache hit rate as a whole-number percentage; `cache N/A` when the
/// endpoint reports no cache detail, and when it reports a zero prompt-token count,
/// which leaves the ratio undefined.
fn cache_readout(app: &App) -> String {
    match app.prompt_cache() {
        Some((cached, prompt)) if prompt > 0 => {
            format!("cache {:.0}%", 100.0 * cached as f64 / prompt as f64)
        }
        _ => "cache N/A".to_string(),
    }
}

/// Total tokens of the most recent endpoint-reported usage; `tok N/A` when the
/// endpoint reported none.
fn tokens_readout(app: &App) -> String {
    match app.last_total_tokens() {
        Some(total) => format!("tok {total}"),
        None => "tok N/A".to_string(),
    }
}

/// The footer's one line: the help hint pinned to the lower left and the metrics
/// pinned to the lower right, padded apart. A row too narrow to hold both drops the hint,
/// never a readout. Once the metrics alone do not fit, the metrics chain
/// shrinks too: whole readouts drop from the left, never half a figure, and the
/// token total is the last thing standing.
fn footer_with_hint(app: &App, width: usize, now: Instant, texts: &Texts) -> Line<'static> {
    let metrics = footer_line(app, now);
    let hint = texts.help_hint;
    // At least one column of padding, as when the metrics alone are wider than the row:
    // either way the hint goes rather than wrapping around into the readouts' space.
    let gap = width
        .saturating_sub(metrics.width())
        .saturating_sub(hint.width());
    if gap == 0 {
        return Line::from(metrics_fitting(app, now, width));
    }
    Line::from(vec![
        Span::styled(hint, theme::chrome()),
        Span::raw(" ".repeat(gap)),
        Span::raw(metrics),
    ])
}

/// The footer's readouts, in the order the row shows them.
fn footer_readouts(app: &App, now: Instant) -> [String; 4] {
    let live = app.live_tps(now).or(app.last_tps());
    [
        tps_readout(live),
        format!("avg {}", tps_readout(app.session_tps())),
        cache_readout(app),
        tokens_readout(app),
    ]
}

/// The footer's one line: live (or last settled) TPS, the session average, the
/// cache readout, and the endpoint-reported token total, joined with the same
/// middle dot the input title uses. The live figure falls back to the last settled
/// reply's rate so the footer stays informative while idle.
fn footer_line(app: &App, now: Instant) -> String {
    footer_readouts(app, now).join(" · ")
}

/// The longest tail of the readout chain that fits `width` columns: the live rate
/// drops first, then `avg`, then the cache figure. The token total is never dropped;
/// when even it cannot fit, the row shows nothing rather than half a figure.
fn metrics_fitting(app: &App, now: Instant, width: usize) -> String {
    let readouts = footer_readouts(app, now);
    for dropped in 0..readouts.len() {
        let chain = readouts[dropped..].join(" · ");
        if chain.width() <= width {
            return chain;
        }
    }
    String::new()
}

/// One entry in the request-ordered display timeline. `request` is retained in the
/// sort key as a deterministic tie-break; user and agent phases share an order.
struct HistoryTurn<'a> {
    order: u64,
    phase: TurnPhase,
    request: Option<RequestId>,
    role: Role,
    label: &'a str,
    content: &'a str,
    parts: &'a [Part],
}

/// The history as one request-ordered timeline: finalized messages, held sends, and
/// non-empty in-flight agent partials. A dispatched user turn is already in
/// `messages` with the same request/order as its `Reply`; its prompt is deliberately
/// not emitted again from the partial. Empty partials are skipped because the input
/// hint already says that a reply is waiting or streaming.
fn history_lines(app: &App, width: usize) -> Vec<Line<'static>> {
    let metadata = app.message_metadata();
    let mut turns = Vec::new();
    for (index, message) in app.messages.iter().enumerate() {
        let meta = metadata.get(index);
        let label = meta
            .and_then(|meta| meta.label.as_deref())
            .unwrap_or_else(|| app.actor_label(message.role));
        turns.push(HistoryTurn {
            order: meta.map_or(index as u64, |meta| meta.order),
            phase: meta.map_or(TurnPhase::Other, |meta| meta.phase),
            request: meta.and_then(|meta| meta.request),
            role: message.role,
            label,
            content: &message.content,
            parts: &message.parts,
        });
    }
    for send in app.queued_sends() {
        turns.push(HistoryTurn {
            order: send.order,
            phase: TurnPhase::User,
            request: Some(send.id),
            role: Role::User,
            label: app.actor_label(Role::User),
            content: &send.text,
            parts: &[],
        });
    }
    for reply in app.partials() {
        if reply.text.trim().is_empty() {
            continue;
        }
        turns.push(HistoryTurn {
            order: reply.order,
            phase: TurnPhase::Agent,
            request: Some(reply.id),
            role: Role::Agent,
            label: app.actor_label(Role::Agent),
            content: &reply.text,
            parts: &[],
        });
    }
    turns.sort_by_key(|turn| (turn.order, turn.phase.rank(), turn.request.map(|id| id.0)));

    let mut lines = Vec::new();
    let texts = app.texts();
    for turn in turns {
        push_turn(&mut lines, turn.role, turn.label, turn.content, width);
        for part in turn.parts {
            push_part(&mut lines, part, texts, width);
        }
    }
    lines
}

/// Append one typed part as its own labelled block: reasoning under its label, a tool
/// call under the not-executed label with its name, arguments, and id as data. The
/// parts are the app's own voice about the turn, not the turn's content, so they wear
/// the chrome style rather than the actor's.
fn push_part(lines: &mut Vec<Line<'static>>, part: &Part, texts: &Texts, width: usize) {
    let (label, body) = match part {
        Part::Reasoning { text } => (texts.part_reasoning_label, wrap_to_width(text, width)),
        Part::ToolCall {
            id,
            name,
            arguments,
        } => {
            let call = match (name.is_empty(), arguments.is_empty()) {
                (true, true) => String::new(),
                (true, false) => arguments.clone(),
                (false, true) => name.clone(),
                (false, false) => format!("{name}({arguments})"),
            };
            let mut body = Vec::new();
            if !call.is_empty() {
                body.extend(wrap_to_width(&call, width));
            }
            if !id.is_empty() {
                body.extend(wrap_to_width(&format!("id: {id}"), width));
            }
            (texts.part_tool_call_label, body)
        }
    };
    push_block(lines, label, theme::chrome(), &body, theme::chrome());
}

/// Append one turn to `lines`: the actor label, then its content wrapped to the width.
fn push_turn(lines: &mut Vec<Line<'static>>, role: Role, label: &str, content: &str, width: usize) {
    push_block(
        lines,
        label,
        theme::role_label(role),
        &wrap_to_width(content, width),
        theme::role_content(role),
    );
}

/// Append one labelled block to `lines`: the blank separator that keeps it clear of the
/// previous block (never before the first), the label on its own line, then the body's
/// display lines — which arrive wrapped, because a block that indents part of its body
/// has that indent eaten by a second wrap. A history turn and a persona section are the
/// same shape with different styles.
fn push_block(
    lines: &mut Vec<Line<'static>>,
    label: &str,
    label_style: Style,
    body: &[String],
    body_style: Style,
) {
    if !lines.is_empty() {
        lines.push(Line::default());
    }
    lines.push(Line::from(Span::styled(label.to_string(), label_style)));
    for wrapped in body {
        lines.push(Line::from(Span::styled(wrapped.clone(), body_style)));
    }
}

/// Greedy word wrap that hard-splits over-long words; one `String` per output line.
/// Widths are display columns, so a wide character counts as the two cells it fills.
fn wrap_to_width(text: &str, width: usize) -> Vec<String> {
    let width = width.max(1);
    let mut out: Vec<String> = Vec::new();

    for logical in text.split('\n') {
        if logical.is_empty() {
            out.push(String::new());
            continue;
        }

        let mut line = String::new();
        let mut len = 0usize;
        for word in logical.split(' ') {
            let word_len = word.width();
            let separator = usize::from(len > 0);
            if len + separator + word_len <= width {
                if len > 0 {
                    line.push(' ');
                }
                line.push_str(word);
                len += separator + word_len;
            } else {
                if len > 0 {
                    out.push(std::mem::take(&mut line));
                    len = 0;
                }
                for ch in word.chars() {
                    line.push(ch);
                    len += ch.width().unwrap_or(0);
                    if len >= width {
                        out.push(std::mem::take(&mut line));
                        len = 0;
                    }
                }
            }
        }
        if !line.is_empty() {
            out.push(line);
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::time::Duration;

    use ratatui::Terminal;
    use ratatui::backend::TestBackend;
    use ratatui::buffer::Buffer;

    use crate::agent::{PromptCache, Usage};
    use crate::app::RequestId;
    use crate::character::Character;
    use crate::config::{Config, Direction, Field};
    use crate::lang::{EN_US, ES_MX};

    use super::*;

    /// The footer's only hint as the English table says it, so the footer tests below pin
    /// exactly the bytes the footer renders.
    const HELP_HINT: &str = EN_US.help_hint;

    #[test]
    fn wrap_breaks_on_word_boundaries() {
        assert_eq!(wrap_to_width("hello world", 5), vec!["hello", "world"]);
    }

    #[test]
    fn wrap_keeps_a_short_line_whole() {
        assert_eq!(wrap_to_width("hi", 10), vec!["hi"]);
    }

    #[test]
    fn wrap_hard_splits_an_over_long_word() {
        assert_eq!(wrap_to_width("abcdefgh", 3), vec!["abc", "def", "gh"]);
    }

    #[test]
    fn wrap_preserves_blank_lines() {
        assert_eq!(wrap_to_width("a\n\nb", 5), vec!["a", "", "b"]);
    }

    #[test]
    fn wrap_counts_display_columns_for_wide_characters() {
        assert_eq!(wrap_to_width("漢字漢字", 6), vec!["漢字漢", "字"]);
    }

    #[test]
    fn wrap_breaks_before_a_wide_word_that_does_not_fit() {
        assert_eq!(wrap_to_width("漢字 漢字", 5), vec!["漢字", "漢字"]);
    }

    #[test]
    fn tps_readout_formats_one_decimal_or_na() {
        assert_eq!(tps_readout(Some(23.4)), "23.4 tok/s");
        assert_eq!(tps_readout(Some(20.0)), "20.0 tok/s");
        assert_eq!(tps_readout(None), "N/A");
    }

    #[test]
    fn cache_readout_shows_hits_or_na() {
        let mut app = App::new();
        assert_eq!(cache_readout(&app), "cache N/A");

        app.record_usage(Some(Usage {
            prompt_tokens: 2048,
            completion_tokens: 12,
            total_tokens: 2060,
            prompt_tokens_details: Some(PromptCache { cached_tokens: 512 }),
        }));
        assert_eq!(cache_readout(&app), "cache 25%");
    }

    #[test]
    fn cache_readout_is_na_when_prompt_tokens_are_zero() {
        let mut app = App::new();
        app.record_usage(Some(Usage {
            prompt_tokens: 0,
            completion_tokens: 12,
            total_tokens: 12,
            prompt_tokens_details: Some(PromptCache { cached_tokens: 0 }),
        }));
        assert_eq!(cache_readout(&app), "cache N/A");
    }

    #[test]
    fn tokens_readout_shows_the_reported_total_or_na() {
        let mut app = App::new();
        assert_eq!(tokens_readout(&app), "tok N/A");

        app.record_usage(Some(Usage {
            prompt_tokens: 2048,
            completion_tokens: 12,
            total_tokens: 2060,
            prompt_tokens_details: None,
        }));
        assert_eq!(tokens_readout(&app), "tok 2060");
    }

    #[test]
    fn tokens_readout_is_na_when_the_endpoint_reports_a_zero_total() {
        let mut app = App::new();
        app.record_usage(Some(Usage {
            prompt_tokens: 0,
            completion_tokens: 0,
            total_tokens: 0,
            prompt_tokens_details: None,
        }));
        assert_eq!(tokens_readout(&app), "tok N/A");
    }

    #[test]
    fn tokens_readout_survives_a_compaction() {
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
        assert!(
            !app.budget_tokens().1,
            "the recap cleared the measurement the budget was priced from"
        );
        assert_eq!(tokens_readout(&app), "tok 420");
    }

    #[test]
    fn footer_line_joins_the_four_readouts_in_order() {
        let mut app = App::new();
        app.settle_reply(40, Duration::from_secs(2)); // live falls back to last = 20, avg = 20
        app.record_usage(Some(Usage {
            prompt_tokens: 2048,
            completion_tokens: 12,
            total_tokens: 2060,
            prompt_tokens_details: Some(PromptCache { cached_tokens: 512 }),
        }));
        assert_eq!(
            footer_line(&app, Instant::now()),
            "20.0 tok/s · avg 20.0 tok/s · cache 25% · tok 2060"
        );
    }

    #[test]
    fn fresh_app_footer_shows_nothing_measured() {
        let app = App::new();
        assert_eq!(
            footer_line(&app, Instant::now()),
            "N/A · avg N/A · cache N/A · tok N/A"
        );
    }

    /// The settled fixture the narrow-row tests share: a 40-token reply in two
    /// seconds and an endpoint usage, which put the readout chain at exactly 50
    /// columns — `20.0 tok/s · avg 20.0 tok/s · cache 25% · tok 2060`.
    fn settled_app() -> App {
        let mut app = App::new();
        app.settle_reply(40, Duration::from_secs(2));
        app.record_usage(Some(Usage {
            prompt_tokens: 2048,
            completion_tokens: 12,
            total_tokens: 2060,
            prompt_tokens_details: Some(PromptCache { cached_tokens: 512 }),
        }));
        app
    }

    /// A footer line's spans joined into one String, as the row shows them.
    fn footer_text(line: &Line<'static>) -> String {
        line.spans
            .iter()
            .map(|span| span.content.as_ref())
            .collect()
    }

    #[test]
    fn footer_drops_the_live_rate_before_a_narrow_row_clips() {
        let app = settled_app();
        let line = footer_with_hint(&app, 46, Instant::now(), app.texts());

        assert_eq!(
            footer_text(&line),
            "avg 20.0 tok/s · cache 25% · tok 2060",
            "a 46 column row loses the live rate whole, not the tail of the chain",
        );
    }

    #[test]
    fn footer_keeps_cache_and_tokens_at_a_thirty_column_row() {
        let app = settled_app();
        let line = footer_with_hint(&app, 30, Instant::now(), app.texts());

        assert_eq!(footer_text(&line), "cache 25% · tok 2060");
    }

    #[test]
    fn footer_keeps_the_token_total_alone_at_an_eight_column_row() {
        let app = settled_app();
        let line = footer_with_hint(&app, 8, Instant::now(), app.texts());

        assert_eq!(footer_text(&line), "tok 2060");
    }

    #[test]
    fn footer_drops_the_hint_before_it_drops_any_readout() {
        let app = settled_app();
        let line = footer_with_hint(&app, 52, Instant::now(), app.texts());

        assert_eq!(
            footer_text(&line),
            "20.0 tok/s · avg 20.0 tok/s · cache 25% · tok 2060",
            "a row too narrow for hint and metrics together loses the hint, not a readout",
        );
        assert_eq!(line.spans.len(), 1, "no hint means no padding span");
    }

    #[test]
    fn the_configuration_screen_hides_the_name_row_of_a_me_card() {
        let mut app = App::new();
        app.set_config(Config {
            language: crate::lang::Lang::EnUs,
            ..Config::default()
        });
        app.open_config();
        let shown = drawn(100, 30, |frame| render(&app, frame, Instant::now()));
        let rows = screen_rows(&shown, 100, 30);
        assert!(
            rows.iter().any(|row| row.contains("Your name")),
            "without a Me card the row is on screen"
        );

        app.set_self_card(Some(card("Efren")));
        app.open_config();
        let hidden = drawn(100, 30, |frame| render(&app, frame, Instant::now()));
        let rows = screen_rows(&hidden, 100, 30);
        assert!(
            !rows.iter().any(|row| row.contains("Your name")),
            "a Me card that names the user takes the row away"
        );
        assert!(
            rows.iter().any(|row| row.contains("Agent name")),
            "only that row goes; the rest of the screen stays"
        );
        assert_eq!(
            row_holding(&rows, "Enter applies") + 1,
            row_holding(&screen_rows(&shown, 100, 30), "Enter applies"),
            "the box closes one line earlier instead of leaving a gap where the row was"
        );
    }

    #[test]
    fn configuration_rows_window_to_keep_the_selected_field_visible() {
        let mut app = App::new();
        app.set_config(Config {
            language: crate::lang::Lang::EnUs,
            ..Config::default()
        });
        app.open_config();
        for _ in 0..Field::ORDER.len() {
            app.config_move(Direction::Down);
        }
        let buffer = drawn(40, 20, |frame| render(&app, frame, Instant::now()));
        let rows = screen_rows(&buffer, 40, 20);
        assert!(
            rows.iter().any(|row| row.contains("Export file")),
            "the selected tail field is visible on a short screen: {rows:?}"
        );
        assert!(rows.iter().any(|row| row.contains("Session file")));
    }

    #[test]
    fn configuration_rejection_shows_its_localized_error_in_the_popup() {
        let mut app = App::new();
        app.set_config(Config {
            language: crate::lang::Lang::EnUs,
            ..Config::default()
        });
        app.open_config();
        let limit_row = Field::ORDER
            .iter()
            .position(|field| *field == Field::ContextLimit)
            .expect("limit row");
        for _ in 0..limit_row {
            app.config_move(Direction::Down);
        }
        app.config_backspace();
        for c in "abc".chars() {
            app.config_insert(c);
        }
        app.config_move(Direction::Down);
        let error = app
            .close_config(true)
            .expect_err("the invalid draft is rejected");
        assert_eq!(error.field, Field::ContextLimit);
        let buffer = drawn(100, 30, |frame| render(&app, frame, Instant::now()));
        let rows = screen_rows(&buffer, 100, 30);
        assert!(
            rows.iter()
                .any(|row| row.contains("invalid Context limit value: abc")),
            "the error is visible inside the popup: {rows:?}"
        );
        assert_eq!(
            app.config_screen().expect("screen stays open").selected(),
            limit_row,
            "the caret returns to the offending row"
        );
    }

    #[test]
    fn popup_centers_in_the_area_and_clamps_to_it() {
        let centered = popup_rect(Rect::new(0, 0, 100, 30), 62, 7);
        assert_eq!(
            (centered.x, centered.y, centered.width, centered.height),
            (19, 11, 62, 7)
        );

        let clamped = popup_rect(Rect::new(2, 3, 10, 4), 62, 7);
        assert_eq!(
            (clamped.x, clamped.y, clamped.width, clamped.height),
            (2, 3, 10, 4)
        );
    }

    #[test]
    fn footer_pins_the_help_hint_to_the_lower_left() {
        let app = App::new();
        let line = footer_with_hint(&app, 80, Instant::now(), app.texts());

        assert_eq!(
            line.spans.first().map(|span| span.content.as_ref()),
            Some(HELP_HINT),
            "the help key is the only hint the footer carries",
        );
        let rendered = footer_text(&line);
        assert_eq!(rendered.width(), 80, "hint and metrics fill the row");
        assert!(rendered.ends_with("tok N/A"));
    }

    #[test]
    fn footer_drops_the_hint_when_the_row_cannot_hold_both() {
        let app = App::new();
        let line = footer_with_hint(&app, 12, Instant::now(), app.texts());

        assert_eq!(line.spans.len(), 1);
        assert!(!line.spans[0].content.contains(HELP_HINT));
    }

    #[test]
    fn footer_offers_only_the_help_hint_whatever_is_in_play() {
        assert_eq!(hint_of(&App::new()), HELP_HINT);

        let mut directory_only = App::new();
        directory_only.set_characters_dir(Some(PathBuf::from("characters")));
        assert_eq!(
            hint_of(&directory_only),
            HELP_HINT,
            "a character directory no longer adds a footer key",
        );

        assert_eq!(
            hint_of(&with_character_in_play()),
            HELP_HINT,
            "and neither does a character in play",
        );
    }

    /// The lower-left hint the footer's one line opens with.
    fn hint_of(app: &App) -> String {
        footer_with_hint(app, 120, Instant::now(), app.texts())
            .spans
            .first()
            .map(|span| span.content.as_ref().to_string())
            .unwrap_or_default()
    }

    /// Put a card in play the way the picker does, which is what offers the persona key.
    fn with_character_in_play() -> App {
        let mut app = App::new();
        app.open_characters(vec![card("Solo")]);
        app.character_move(Direction::Down);
        assert!(app.pick_character());
        app
    }

    #[test]
    fn footer_pads_the_help_hint_apart_from_the_metrics() {
        let app = with_character_in_play();
        let now = Instant::now();
        let metrics = footer_line(&app, now).width();
        let width = metrics + HELP_HINT.width() + 1;
        let line = footer_with_hint(&app, width, now, app.texts());

        let rendered = footer_text(&line);
        assert_eq!(rendered.width(), width, "hint and metrics fill the row");
        assert!(rendered.starts_with(HELP_HINT));
        assert_eq!(
            line.spans[1].content.as_ref(),
            " ",
            "the padding is the row's slack, not a fixed gap",
        );
    }

    #[test]
    fn footer_drops_the_hint_when_no_column_is_left_to_pad_it() {
        let app = App::new();
        let now = Instant::now();
        let exact = footer_line(&app, now).width() + HELP_HINT.width();

        let line = footer_with_hint(&app, exact, now, app.texts());
        assert_eq!(
            line.spans.len(),
            1,
            "a hint with no padding would run into the metrics, so it goes",
        );

        let roomy = footer_with_hint(&app, exact + 1, now, app.texts());
        assert_eq!(
            roomy.spans.first().map(|span| span.content.as_ref()),
            Some(HELP_HINT),
            "one column of padding is enough to keep it standing",
        );
    }

    #[test]
    fn row_window_keeps_the_caret_inside_the_popup() {
        assert_eq!(row_window(3, 5, 1), 0..3, "a short list needs no window");
        assert_eq!(
            row_window(50, 5, 0),
            0..5,
            "the top clamps at the first row"
        );
        assert_eq!(
            row_window(50, 5, 49),
            45..50,
            "the bottom clamps at the last"
        );
        assert_eq!(row_window(50, 5, 20), 16..21, "otherwise the caret leads");
        assert_eq!(
            row_window(0, 5, 0),
            0..0,
            "an empty directory shows nothing"
        );
        assert_eq!(
            row_window(5, 0, 2),
            0..0,
            "a popup with no inner rows shows nothing"
        );
    }

    #[test]
    fn the_scenario_list_spreads_to_ninety_percent_of_the_area() {
        let wide = Rect::new(0, 0, 100, 30);
        assert_eq!(picker_width(CharStep::Scenario, wide), 90);
        assert_eq!(picker_width(CharStep::Greeting, wide), 90);
        assert_eq!(picker_width(CharStep::Characters, wide), CHARACTERS_WIDTH);

        let narrow = Rect::new(0, 0, 50, 30);
        assert_eq!(
            picker_width(CharStep::Scenario, narrow),
            45,
            "ninety percent of a fifty column area, not the card list's fixed width",
        );
        assert_eq!(
            picker_width(CharStep::Greeting, narrow),
            45,
            "an opening is a sentence too, so it takes the scenario list's width",
        );
        assert_eq!(
            picker_width(CharStep::Characters, narrow),
            50,
            "the card list clamps to the area it sits in",
        );
        assert_eq!(
            picker_width(CharStep::Scenario, Rect::ZERO),
            0,
            "an area with no columns gets no popup",
        );
    }

    #[test]
    fn a_long_scenario_wraps_onto_marker_indented_lines() {
        let row = "  A storm breaks over the glade, and something is wrong with the heart-tree."
            .to_string();
        let entries = picker_entries(std::slice::from_ref(&row), CharStep::Scenario, 20);

        let lines = &entries[0];
        assert!(
            lines.len() > 1,
            "the entry claims more than one display line"
        );
        assert!(
            lines.iter().all(|line| line.starts_with("  ")),
            "every line keeps the marker's indent",
        );
        assert!(
            lines.iter().all(|line| line.width() <= 20),
            "no line spills past the popup",
        );
        let rejoined = lines
            .iter()
            .map(|line| line.trim())
            .collect::<Vec<_>>()
            .join(" ");
        assert_eq!(
            rejoined,
            row.trim_start(),
            "the whole scenario survives the wrap"
        );
    }

    #[test]
    fn the_scenario_list_leads_with_none_over_the_cards_own_texts() {
        let mut app = App::new();
        app.open_characters(vec![card_with_scenarios(
            "Aurelia",
            &[
                "A storm breaks over the glade.",
                "Something is wrong with the heart-tree.",
            ],
        )]);
        app.character_move(Direction::Down);
        assert!(!app.pick_character(), "two scenarios ask which one to play",);

        let screen = app.char_screen().expect("the screen is still open");
        assert_eq!(screen.step(), CharStep::Scenario);
        let rows = character_rows(
            screen,
            app.character_path(),
            app.texts(),
            &app.config().user_name,
        );
        assert_eq!(
            rows[0],
            format!("{INACTIVE_MARKER}{}", app.texts().none_row),
            "row 0 opts out of the scenario clause, in the interface's own language",
        );
        assert_eq!(
            rows[1..],
            [
                format!("{INACTIVE_MARKER}A storm breaks over the glade."),
                format!("{INACTIVE_MARKER}Something is wrong with the heart-tree."),
            ],
            "the card's scenarios are the rows under it, in the order they were harvested",
        );
    }

    #[test]
    fn the_opening_list_is_the_openings_themselves_and_wraps_like_the_scenario_list() {
        let own = "Easy there. The glade does not bite, though it is watching.";
        let alternate = "The glade has been expecting you since the heart-tree began to fail.";
        let mut app = App::new();
        app.open_characters(vec![card_with_openings("Aria", own, &[alternate])]);
        app.character_move(Direction::Down);
        assert!(
            !app.pick_character(),
            "a card with no scenario and two openings still asks which opening",
        );

        let screen = app.char_screen().expect("the screen is still open");
        assert_eq!(screen.step(), CharStep::Greeting);
        let rows = character_rows(
            screen,
            app.character_path(),
            app.texts(),
            &app.config().user_name,
        );
        assert_eq!(
            rows,
            [
                format!("{INACTIVE_MARKER}{own}"),
                format!("{INACTIVE_MARKER}{alternate}"),
            ],
            "one row per opening, the card's own first, and no placeholder row",
        );

        let entries = picker_entries(&rows, CharStep::Greeting, 20);
        assert_eq!(entries.len(), rows.len(), "one entry per row");
        for (entry, row) in entries.iter().zip(&rows) {
            assert!(
                entry.len() > 1,
                "an opening claims more than one display line"
            );
            assert!(
                entry.iter().all(|line| line.starts_with("  ")),
                "every line keeps the marker's indent",
            );
            assert!(
                entry.iter().all(|line| line.width() <= 20),
                "no line spills past the popup",
            );
            let rejoined = entry
                .iter()
                .map(|line| line.trim())
                .collect::<Vec<_>>()
                .join(" ");
            assert_eq!(
                rejoined,
                row.trim_start(),
                "the whole opening survives the wrap"
            );
        }
    }

    #[test]
    fn duplicate_card_names_mark_only_the_active_path() {
        let mut first = card("Same");
        first.path = PathBuf::from("a/Same.json");
        let mut second = card("Same");
        second.path = PathBuf::from("b/Same.json");
        let cards = vec![first, second];
        let mut app = App::new();
        app.open_characters(cards.clone());
        app.character_move(Direction::Down);
        app.character_move(Direction::Down);
        assert!(app.pick_character());

        app.open_characters(cards);
        let screen = app.char_screen().expect("the picker is open");
        let rows = character_rows(
            screen,
            app.character_path(),
            app.texts(),
            &app.config().user_name,
        );
        assert_eq!(rows[1], format!("{INACTIVE_MARKER}Same"));
        assert_eq!(rows[2], format!("{ACTIVE_MARKER}Same"));
    }

    #[test]
    fn the_card_list_still_cuts_each_name_to_one_line() {
        let row = "* A very long character name indeed".to_string();
        let entries = picker_entries(std::slice::from_ref(&row), CharStep::Characters, 12);

        assert_eq!(
            entries,
            vec![vec![fit_to_width(&row, 12)]],
            "one cut line, marker and all",
        );
    }

    #[test]
    fn fit_to_width_cuts_a_row_to_the_columns_it_has() {
        assert_eq!(fit_to_width("  You were attacked", 10), "  You were");
        assert_eq!(
            fit_to_width("short", 10),
            "short",
            "a row that fits is untouched"
        );
        assert_eq!(
            fit_to_width("漢字漢字", 5),
            "漢字",
            "a wide glyph counts twice"
        );
        assert_eq!(fit_to_width("ab", 0), "", "no column, no text");
    }

    #[test]
    fn the_picker_rows_expand_the_card_macros() {
        let mut app = App::new();
        app.set_config(Config {
            user_name: "Efren".to_string(),
            ..Config::default()
        });
        app.open_characters(vec![card_with_openings(
            "Aria",
            "{{char}} greets {{user}}.",
            &["{{user}} answers {{char}}."],
        )]);
        app.character_move(Direction::Down);
        assert!(!app.pick_character(), "two openings ask which one");

        let screen = app.char_screen().expect("the screen is still open");
        let rows = character_rows(
            screen,
            app.character_path(),
            app.texts(),
            &app.config().user_name,
        );

        assert_eq!(
            rows,
            [
                format!("{INACTIVE_MARKER}Aria greets Efren."),
                format!("{INACTIVE_MARKER}Efren answers Aria."),
            ],
            "what the row says is what the character will say"
        );
    }

    #[test]
    fn the_persona_screen_expands_the_card_macros() {
        let mut app = App::new();
        app.set_config(Config {
            user_name: "Efren".to_string(),
            ..Config::default()
        });
        let mut with_macro = card("Aria");
        with_macro.description = "{{char}} guides {{user}}.".to_string();
        app.open_characters(vec![with_macro]);
        app.character_move(Direction::Down);
        assert!(app.pick_character());

        assert!(
            line_texts(&shown_lines(&app, 60)).contains(&"Aria guides Efren."),
            "the screen shows the text the model reads"
        );
    }

    #[test]
    fn scroll_window_clamps_both_ends_of_the_scroll() {
        assert_eq!(
            scroll_window(5, 10, 0),
            0..5,
            "content that already fits needs no window"
        );
        assert_eq!(scroll_window(21, 14, 0), 0..14, "the first line leads");
        assert_eq!(
            scroll_window(21, 14, 7),
            7..21,
            "one page down runs to the last line"
        );
        assert_eq!(
            scroll_window(21, 14, 999),
            7..21,
            "however far the counter went, the tail is the tail"
        );
        assert_eq!(scroll_window(0, 5, 0), 0..0, "no content, no lines");
        assert_eq!(
            scroll_window(21, 0, 3),
            0..0,
            "a popup with no inner rows shows nothing"
        );
    }

    /// A card with every section the persona screen reads, and two scenarios so one can
    /// be in play while the other waits.
    fn detailed_card() -> Character {
        Character {
            name: "Aria".to_string(),
            path: PathBuf::from("characters/aria.json"),
            scenarios: vec![
                "A storm breaks over the glade.".to_string(),
                "The heart-tree is dying.".to_string(),
            ],
            description: "A dryad of the Eldoria glade.".to_string(),
            personality: "warm, watchful".to_string(),
            system_notes: "Never break character.".to_string(),
            post_history: "Keep each reply short: two paragraphs at most.".to_string(),
            first_mes: String::new(),
            greetings: Vec::new(),
            art: None,
        }
    }

    /// Walk the picker through both its steps to land on the card's first scenario.
    fn pick_first_scenario(app: &mut App) {
        app.open_characters(vec![detailed_card()]);
        app.character_move(Direction::Down);
        app.pick_character();
        app.character_move(Direction::Down);
        assert!(app.pick_character(), "the scenario step commits");
    }

    /// The persona screen's lines for the card in play: the card is the only thing the
    /// screen can read, so a test that has none has no screen to ask about.
    fn shown_lines(app: &App, width: usize) -> Vec<Line<'static>> {
        persona_lines(
            app.persona_card().expect("a card is in play"),
            app.persona_scenario(),
            app.texts(),
            width,
            &app.config().user_name,
        )
    }

    #[test]
    fn the_persona_screen_shows_the_card_section_by_section() {
        let mut app = App::new();
        pick_first_scenario(&mut app);

        let lines = shown_lines(&app, 60);
        let texts = line_texts(&lines);
        assert_eq!(
            texts.first(),
            Some(&"Character"),
            "the screen opens on the name"
        );
        for expected in [
            "Aria",
            "Description",
            "A dryad of the Eldoria glade.",
            "Personality",
            "warm, watchful",
            "Scenario",
            "A storm breaks over the glade.",
            "Scenarios",
            "Notes",
            "Never break character.",
            "After the conversation",
            "Keep each reply short: two paragraphs at most.",
            "File",
            "characters/aria.json",
        ] {
            assert!(
                texts.contains(&expected),
                "{expected} missing from {texts:?}"
            );
        }
        let position = |label: &str| {
            texts
                .iter()
                .position(|line| line == &label)
                .unwrap_or_else(|| panic!("{label} missing from {texts:?}"))
        };
        let post_history = position("After the conversation");
        assert!(
            position("Notes") < post_history && post_history < position("File"),
            "the post-history section sits between the notes and the file: {texts:?}"
        );
        assert!(
            post_history < position("Keep each reply short: two paragraphs at most."),
            "its text follows its own heading: {texts:?}"
        );
        assert!(
            texts.contains(&"* A storm breaks over the glade."),
            "the scenario in play is marked in the list: {texts:?}"
        );
        assert!(
            texts.contains(&"  The heart-tree is dying."),
            "and the one waiting its turn is not: {texts:?}"
        );
    }

    #[test]
    fn a_sparse_card_shows_only_the_sections_it_has() {
        let mut app = App::new();
        app.open_characters(vec![card("Solo")]);
        app.character_move(Direction::Down);
        assert!(app.pick_character());

        let lines = shown_lines(&app, 60);
        assert_eq!(
            line_texts(&lines),
            ["Character", "Solo", "", "File", "Solo.json"],
            "a card with no description, personality, notes, or scenario is its name and its file",
        );
    }

    #[test]
    fn a_blank_post_history_adds_no_section() {
        let mut app = App::new();
        let mut card = detailed_card();
        card.post_history = String::new();
        app.open_characters(vec![card]);
        app.character_move(Direction::Down);
        app.pick_character();
        app.character_move(Direction::Down);
        assert!(app.pick_character(), "the scenario step commits");

        let lines = shown_lines(&app, 60);
        let texts = line_texts(&lines);
        assert!(
            !texts.contains(&"After the conversation"),
            "a blank field sheds its heading: {texts:?}"
        );
        assert!(
            texts.contains(&"Notes") && texts.contains(&"File"),
            "while the sections around it stay: {texts:?}"
        );
    }

    #[test]
    fn the_persona_screen_spreads_to_ninety_percent_of_the_area() {
        let mut app = App::new();
        app.open_characters(vec![card("Solo")]);
        app.character_move(Direction::Down);
        assert!(app.pick_character());
        app.open_persona();

        let buffer = drawn(100, 30, |frame| render(&app, frame, Instant::now()));

        // A sparse card is five display lines in a seven row box, which centers on row 9
        // of the history's twenty-six: the frame runs from column 5 to column 94 of the
        // hundred, with a blank column left on each side of it.
        assert_ne!(symbol_at(&buffer, 5, 9), " ", "the popup's left edge");
        assert_ne!(symbol_at(&buffer, 94, 9), " ", "and its right edge");
        assert_eq!(
            symbol_at(&buffer, 4, 9),
            " ",
            "ninety columns of a hundred, no more"
        );
        assert_eq!(symbol_at(&buffer, 95, 9), " ");
    }

    #[test]
    fn a_card_taller_than_the_screen_reaches_its_tail_only_by_scrolling() {
        let mut app = App::new();
        pick_first_scenario(&mut app);
        // The loop records the viewport the twenty row terminal leaves: twenty rows less
        // the input block, the footer, and the history's borders.
        app.set_viewport_height(14);
        app.open_persona();

        let opened = drawn(100, 20, |frame| render(&app, frame, Instant::now()));
        let opened_text = screen_text(&opened, 100, 20);
        assert!(
            opened_text.contains("Character"),
            "the screen opens on the card's first line"
        );
        assert!(
            !opened_text.contains("characters/aria.json"),
            "and the card's last section is past its edge:\n{opened_text}"
        );

        app.persona_scroll_page(Direction::Down);
        app.persona_scroll_page(Direction::Down);
        let scrolled = drawn(100, 20, |frame| render(&app, frame, Instant::now()));
        assert!(
            screen_text(&scrolled, 100, 20).contains("characters/aria.json"),
            "two pages down the tail is on screen, and the second page did not overshoot it",
        );

        app.persona_home();
        let topped = drawn(100, 20, |frame| render(&app, frame, Instant::now()));
        assert_eq!(
            screen_text(&topped, 100, 20),
            opened_text,
            "and Home puts the whole view back",
        );
    }

    #[test]
    fn help_lines_hold_every_section_and_every_key_under_it() {
        for texts in [&EN_US, &ES_MX] {
            let lines = help_lines(texts, 80);
            let rendered = line_texts(&lines)
                .iter()
                .map(|line| line.trim())
                .collect::<Vec<_>>()
                .join(" ");
            for section in texts.help_sections {
                assert!(rendered.contains(section.title), "{:?}", section.title);
                for row in section.rows {
                    assert!(rendered.contains(row.keys), "{:?}", row.keys);
                    assert!(rendered.contains(row.action), "{:?}", row.action);
                }
            }
        }
    }

    #[test]
    fn the_help_screen_opens_on_its_first_section_and_pages_to_its_tail() {
        let mut app = App::new();
        app.set_viewport_height(14);
        app.open_help();

        let opened = drawn(100, 20, |frame| render(&app, frame, Instant::now()));
        let opened_text = screen_text(&opened, 100, 20);
        let first = EN_US.help_sections.first().expect("help has sections");
        let last = EN_US.help_sections.last().expect("help has sections");
        assert!(opened_text.contains(first.title), "{opened_text}");
        assert!(
            !opened_text.contains(last.title),
            "the tail is past the first page:\n{opened_text}"
        );

        for _ in 0..20 {
            app.help_scroll_page(Direction::Down);
        }
        let tail = drawn(100, 20, |frame| render(&app, frame, Instant::now()));
        let tail_text = screen_text(&tail, 100, 20);
        assert!(
            tail_text.contains(last.title),
            "paging reaches the last section:\n{tail_text}"
        );
        assert!(
            tail_text.contains(EN_US.help_keys_hint),
            "the scroll hint stays on the popup's bottom border"
        );

        app.help_home();
        let topped = drawn(100, 20, |frame| render(&app, frame, Instant::now()));
        assert_eq!(
            screen_text(&topped, 100, 20),
            opened_text,
            "and Home puts the first section back on top",
        );
    }

    /// Every cell the frame drew, rows run together — enough to ask whether a string made
    /// it onto the screen at all, and where it did not.
    fn screen_text(buffer: &Buffer, width: u16, height: u16) -> String {
        (0..height)
            .flat_map(|y| (0..width).map(move |x| symbol_at(buffer, x, y)))
            .collect()
    }

    #[test]
    fn the_input_caret_is_left_only_while_a_popup_is_open() {
        let app = App::new();
        assert!(input_owns_caret(&app));

        let mut open_config = App::new();
        open_config.open_config();
        assert!(!input_owns_caret(&open_config));

        let mut open_characters = App::new();
        open_characters.open_characters(Vec::new());
        assert!(!input_owns_caret(&open_characters));

        let mut open_persona = App::new();
        open_persona.open_persona();
        assert!(!input_owns_caret(&open_persona));

        let mut open_help = App::new();
        open_help.open_help();
        assert!(!input_owns_caret(&open_help));
    }

    fn rendered(lines: &[Line<'static>]) -> Vec<String> {
        lines
            .iter()
            .map(|line| {
                line.spans
                    .iter()
                    .map(|span| span.content.as_ref())
                    .collect()
            })
            .collect()
    }

    /// The text of each rendered line: a history line is exactly one span and a blank
    /// separator is none, so a line's text is its first span's content.
    fn line_texts<'a>(lines: &'a [Line<'_>]) -> Vec<&'a str> {
        lines
            .iter()
            .map(|line| match line.spans.first() {
                Some(span) => span.content.as_ref(),
                None => "",
            })
            .collect()
    }

    fn span_texts<'a>(spans: &'a [Span<'_>]) -> Vec<&'a str> {
        spans.iter().map(|span| span.content.as_ref()).collect()
    }

    #[test]
    fn budget_readout_marks_the_unmeasured_estimate() {
        let mut app = App::new();
        app.push_message(Role::User, "hello");

        assert_eq!(budget_readout(&app, 8000), "~5/8000 tok");
    }

    #[test]
    fn budget_readout_shows_the_measured_prompt_until_a_new_turn_arrives() {
        let mut app = App::new();
        app.push_message(Role::User, "hello");
        app.record_usage(Some(Usage {
            prompt_tokens: 3000,
            completion_tokens: 200,
            total_tokens: 3200,
            prompt_tokens_details: None,
        }));

        assert_eq!(
            budget_readout(&app, 8000),
            "3000/8000 tok",
            "the endpoint measured every turn on record, so nothing stands estimated"
        );

        app.push_message(Role::Agent, "a nice reply");
        assert_eq!(
            budget_readout(&app, 8000),
            "~3007/8000 tok",
            "the turn added after the measurement is an estimate again"
        );
    }

    #[test]
    fn history_lines_prefixes_each_role() {
        let mut app = App::new();
        app.push_message(Role::User, "hi");
        app.push_message(Role::Agent, "hello");
        app.push_message(Role::System, "note");
        app.push_message(Role::Summary, "recap");

        assert_eq!(
            rendered(&history_lines(&app, 40)),
            vec![
                "You", "hi", "", "Persona", "hello", "", "system", "note", "", "summary", "recap",
            ]
        );
    }

    #[test]
    fn reasoning_and_tool_calls_are_visible() {
        let mut app = App::new();
        app.push_message(Role::User, "hi");
        app.begin(RequestId(0), "hi".to_string());
        app.finalize_for_epoch(
            RequestId(0),
            Ok("Let me check".to_string()),
            vec![
                Part::Reasoning {
                    text: "The user wants weather".to_string(),
                },
                Part::ToolCall {
                    id: "call_1".to_string(),
                    name: "get_weather".to_string(),
                    arguments: "{\"city\": \"Paris\"}".to_string(),
                },
            ],
            None,
            0,
        );

        assert_eq!(
            rendered(&history_lines(&app, 40)),
            vec![
                "You",
                "hi",
                "",
                "Persona",
                "Let me check",
                "",
                "reasoning",
                "The user wants weather",
                "",
                "tool call (not executed)",
                "get_weather({\"city\": \"Paris\"})",
                "id: call_1",
            ]
        );
    }

    #[test]
    fn history_lines_wraps_to_the_viewport_width() {
        let mut app = App::new();
        app.push_message(Role::User, "hello world");

        assert_eq!(
            rendered(&history_lines(&app, 5)),
            vec!["You", "hello", "world"]
        );
    }

    #[test]
    fn history_lines_shows_non_empty_partials_after_the_history() {
        let mut app = App::new();
        app.push_message(Role::User, "question");
        app.begin(RequestId(0), "question".to_string());
        app.append_delta(RequestId(0), "streaming");
        app.begin(RequestId(1), "prompt".to_string());

        assert_eq!(
            rendered(&history_lines(&app, 40)),
            vec!["You", "question", "", "Persona", "streaming"]
        );
    }

    #[test]
    fn history_lines_orders_queued_and_streaming_turns_by_request_id() {
        let mut app = App::new();
        app.push_message(Role::User, "question");
        app.begin(RequestId(0), "question".to_string());
        app.append_delta(RequestId(0), "streaming");
        app.queue_send(RequestId(1), "queued".to_string());
        app.queue_send(RequestId(2), "last".to_string());

        assert_eq!(
            rendered(&history_lines(&app, 40)),
            vec![
                "You",
                "question",
                "",
                "Persona",
                "streaming",
                "",
                "You",
                "queued",
                "",
                "You",
                "last"
            ],
            "a later queued question follows the reply it is waiting for"
        );

        // Settle the first request, then dispatch the next one. Its user turn comes
        // from the queue exactly once; the partial supplies only the agent side.
        app.finalize(RequestId(0), Ok("streaming".to_string()), None);
        assert_eq!(app.dispatch_next(), Some(RequestId(1)));
        app.append_delta(RequestId(1), "answer");
        assert_eq!(
            rendered(&history_lines(&app, 40)),
            vec![
                "You",
                "question",
                "",
                "Persona",
                "streaming",
                "",
                "You",
                "queued",
                "",
                "Persona",
                "answer",
                "",
                "You",
                "last"
            ],
            "the dispatched user turn is deduplicated from its own partial"
        );
    }

    #[test]
    fn history_lines_puts_actor_and_message_on_separate_lines() {
        let mut app = App::new();
        app.push_message(Role::User, "hi");
        app.push_message(Role::Agent, "hello");

        assert_eq!(
            line_texts(&history_lines(&app, 40)),
            ["You", "hi", "", "Persona", "hello"]
        );
    }

    #[test]
    fn history_lines_label_the_actors_with_the_names_in_force() {
        let mut app = App::new();
        app.set_config(Config {
            user_name: "Efren".to_string(),
            agent_name: "Aria".to_string(),
            ..Config::default()
        });
        app.push_message(Role::User, "hi");
        app.push_message(Role::Agent, "hello");

        assert_eq!(
            line_texts(&history_lines(&app, 40)),
            ["Efren", "hi", "", "Aria", "hello"]
        );
    }

    #[test]
    fn history_lines_uses_labels_captured_with_each_turn() {
        let mut app = App::new();
        app.set_config(Config {
            user_name: "Before".to_string(),
            agent_name: "Old".to_string(),
            ..Config::default()
        });
        app.push_message(Role::User, "hi");
        app.push_message(Role::Agent, "hello");

        app.set_config(Config {
            user_name: "After".to_string(),
            agent_name: "New".to_string(),
            ..Config::default()
        });
        assert_eq!(
            line_texts(&history_lines(&app, 40)),
            ["Before", "hi", "", "Old", "hello"],
            "the renderer uses the labels committed with the turns"
        );
    }

    /// A scanned card, as the picker holds it after the loop's scan.
    fn card(name: &str) -> Character {
        Character {
            name: name.to_string(),
            path: PathBuf::from(format!("{name}.json")),
            scenarios: Vec::new(),
            description: String::new(),
            personality: String::new(),
            system_notes: String::new(),
            post_history: String::new(),
            first_mes: String::new(),
            greetings: Vec::new(),
            art: None,
        }
    }

    /// The same card with the scenarios the picker's second step lists under its
    /// `(none)` row.
    fn card_with_scenarios(name: &str, scenarios: &[&str]) -> Character {
        Character {
            scenarios: scenarios
                .iter()
                .map(|scenario| (*scenario).to_string())
                .collect(),
            ..card(name)
        }
    }

    /// The same card with the openings the picker's third step lists: `first_mes` is
    /// its own opening, and `greetings` the alternates offered beside it — together the
    /// rows of that step, one apiece.
    fn card_with_openings(name: &str, first_mes: &str, greetings: &[&str]) -> Character {
        Character {
            first_mes: first_mes.to_string(),
            greetings: greetings
                .iter()
                .map(|greeting| (*greeting).to_string())
                .collect(),
            ..card(name)
        }
    }

    #[test]
    fn a_character_in_play_labels_the_agent_turns() {
        let mut app = App::new();
        app.set_config(Config {
            agent_name: "Aria".to_string(),
            ..Config::default()
        });
        app.open_characters(vec![card("Solo")]);
        app.character_move(Direction::Down);
        assert!(app.pick_character());
        app.push_message(Role::Agent, "as you wish");

        assert_eq!(
            line_texts(&history_lines(&app, 40)),
            ["system", "character: Solo", "", "Solo", "as you wish"],
            "the character's name, not the configured one, authors the reply",
        );
    }

    #[test]
    fn history_lines_separates_turns_without_a_leading_or_trailing_blank() {
        let mut app = App::new();
        app.push_message(Role::User, "hi");
        app.push_message(Role::Agent, "hello");

        let lines = history_lines(&app, 40);
        let texts = line_texts(&lines);
        assert!(!texts[0].is_empty(), "the first line is a label");
        assert!(
            texts.last().is_some_and(|text| !text.is_empty()),
            "the last line is content"
        );
        let blanks = texts.iter().filter(|text| text.is_empty()).count();
        assert_eq!(blanks, app.messages.len() - 1, "one gap between turns");
    }

    #[test]
    fn history_lines_wraps_content_but_never_the_label() {
        let mut app = App::new();
        app.push_message(
            Role::User,
            "the quick brown fox jumps over the lazy dog again",
        );

        let lines = history_lines(&app, 12);
        let texts = line_texts(&lines);
        assert_eq!(texts[0], "You", "the label stands on its own line");
        assert!(texts.len() > 2, "the content wraps onto more than one line");
        assert!(
            texts[1..].iter().any(|text| !text.is_empty()),
            "the message itself is still on the screen"
        );
    }

    #[test]
    fn history_lines_renders_an_in_flight_partial_as_a_separated_agent_turn() {
        let mut app = App::new();
        app.push_message(Role::User, "q");
        app.begin(RequestId(1), "q".to_string());
        app.append_delta(RequestId(1), "streaming");

        let lines = history_lines(&app, 40);
        let texts = line_texts(&lines);
        assert!(
            texts.ends_with(&["", "Persona", "streaming"]),
            "the partial brings its own separator, so nothing jumps when it settles"
        );
    }

    #[test]
    fn history_lines_skips_an_empty_partial() {
        let mut app = App::new();
        app.push_message(Role::User, "q");
        app.begin(RequestId(1), "q".to_string());
        app.append_delta(RequestId(1), "   ");

        assert_eq!(line_texts(&history_lines(&app, 40)), ["You", "q"]);
    }

    #[test]
    fn history_lines_labels_a_summary_turn_as_summary() {
        let mut app = App::new();
        app.push_message(Role::Summary, "recap");

        let lines = history_lines(&app, 40);
        let texts = line_texts(&lines);
        assert!(texts.contains(&"summary"));
        assert!(!texts.contains(&"system"), "a recap is not a notice");
    }

    #[test]
    fn input_title_marks_the_phases_of_an_outstanding_request_in_yellow() {
        let app = App::new();
        let spans = input_title(&app, app.texts());
        assert_eq!(
            span_texts(&spans),
            ["Type a message, Enter to send. Ctrl-J: newline. Ctrl-C to quit."]
        );

        let mut app = App::new();
        app.begin(RequestId(0), "prompt".to_string());
        let waiting = input_title(&app, app.texts())
            .into_iter()
            .find(|span| span.content.as_ref() == "(waiting...)")
            .expect("a request with no delta yet marks the prompt as waiting");
        assert_eq!(waiting.style.fg, Some(Color::Yellow));

        app.append_delta(RequestId(0), "arriving");
        let spans = input_title(&app, app.texts());
        let streaming = spans
            .iter()
            .find(|span| span.content.as_ref() == "(streaming...)")
            .expect("the first delta marks the prompt as streaming");
        assert_eq!(streaming.style.fg, Some(Color::Yellow));
        assert!(
            !spans
                .iter()
                .any(|span| span.content.as_ref() == "(waiting...)"),
            "the first delta ends the wait"
        );
    }

    #[test]
    fn the_input_frame_lights_only_while_the_input_takes_keystrokes() {
        let app = App::new();
        assert_eq!(input_frame_style(&app), theme::input_frame());

        let mut open_config = App::new();
        open_config.open_config();
        assert_eq!(input_frame_style(&open_config), theme::chrome());

        let mut open_characters = App::new();
        open_characters.open_characters(Vec::new());
        assert_eq!(input_frame_style(&open_characters), theme::chrome());

        let mut open_persona = App::new();
        open_persona.open_persona();
        assert_eq!(input_frame_style(&open_persona), theme::chrome());

        let mut open_help = App::new();
        open_help.open_help();
        assert_eq!(input_frame_style(&open_help), theme::chrome());
    }

    #[test]
    fn visible_window_pins_to_the_bottom_and_pulls_up_by_the_scrollback() {
        assert_eq!(visible_window(100, 10, 0), 90..100);
        assert_eq!(visible_window(100, 10, 5), 85..95);
        assert_eq!(
            visible_window(100, 10, usize::MAX),
            0..10,
            "the top clamps at the first line"
        );
    }

    #[test]
    fn visible_window_has_nothing_to_scroll_when_the_content_fits() {
        assert_eq!(visible_window(3, 10, 0), 0..3);
        assert_eq!(visible_window(3, 10, usize::MAX), 0..3);
    }

    #[test]
    fn visible_window_reaches_the_start_of_a_history_longer_than_u16() {
        let total = usize::from(u16::MAX) + 1_000;
        assert_eq!(visible_window(total, 10, usize::MAX), 0..10);
    }

    #[test]
    fn visible_window_handles_an_empty_viewport() {
        assert_eq!(visible_window(usize::MAX, 0, 0), usize::MAX..usize::MAX);
        assert_eq!(visible_window(0, 0, 0), 0..0);
    }

    #[test]
    fn the_bar_takes_the_last_inner_column_never_the_text() {
        let inner = Rect::new(1, 1, 40, 20);
        let bar = scrollbar_column(inner);
        assert_eq!(
            (bar.x, bar.y, bar.width, bar.height),
            (40, 1, 1, 20),
            "inside the border, as tall as the viewport",
        );
        assert_eq!(
            inner.width - bar.width,
            39,
            "the text wraps in the other 39"
        );

        assert_eq!(
            scrollbar_column(Rect::new(0, 0, 1, 20)),
            Rect::ZERO,
            "a lone inner column belongs to the text",
        );
        assert_eq!(scrollbar_column(Rect::ZERO), Rect::ZERO);
    }

    #[test]
    fn the_bar_measures_the_window_the_history_slices() {
        assert_eq!(
            scrollbar_state(100, visible_window(100, 10, 0).start, 10),
            Some(
                ScrollbarState::new(91)
                    .position(90)
                    .viewport_content_length(10)
            ),
            "91 places a 10-line viewport can start in 100 lines, pinned at the last",
        );
        assert_eq!(
            scrollbar_state(100, visible_window(100, 10, 25).start, 10)
                .map(|state| state.get_position()),
            Some(65),
            "scrolling up moves the thumb up the track",
        );
        assert_eq!(
            scrollbar_state(100, visible_window(100, 10, usize::MAX).start, 10)
                .map(|state| state.get_position()),
            Some(0),
            "the Home sentinel still reads as the first line",
        );
    }

    #[test]
    fn the_bar_grows_with_the_window_it_is_measured_in() {
        assert_eq!(
            scrollbar_state(100, 0, 20),
            Some(
                ScrollbarState::new(81)
                    .position(0)
                    .viewport_content_length(20)
            ),
            "a taller window leaves fewer places to scroll, which is a longer thumb",
        );
        assert_eq!(
            scrollbar_state(100, 0, 10),
            Some(
                ScrollbarState::new(91)
                    .position(0)
                    .viewport_content_length(10)
            ),
        );
    }

    #[test]
    fn the_bar_stays_hidden_while_the_history_fits() {
        assert_eq!(
            scrollbar_state(10, 0, 10),
            None,
            "content ending on the viewport's last row has nothing to scroll",
        );
        assert_eq!(scrollbar_state(3, 0, 10), None);
        assert_eq!(
            scrollbar_state(11, 1, 10),
            Some(
                ScrollbarState::new(2)
                    .position(1)
                    .viewport_content_length(10)
            ),
            "one line over the edge is one place to scroll, and the bar shows it",
        );
    }

    #[test]
    fn wrap_treats_a_zero_width_as_one_column() {
        assert_eq!(wrap_to_width("ab", 0), vec!["a", "b"]);
    }

    #[test]
    fn wrap_gives_a_wide_character_that_cannot_fit_its_own_line() {
        assert_eq!(wrap_to_width("漢", 1), vec!["漢"]);
    }

    #[test]
    fn the_api_key_row_is_masked_and_other_rows_are_not() {
        assert_eq!(masked_value(Field::ApiKey, "sk-secret"), API_KEY_MASK);
        assert_eq!(
            masked_value(Field::ApiKey, "a much longer secret"),
            API_KEY_MASK,
            "the mask is one width whatever the secret's length"
        );
        assert_eq!(masked_value(Field::ApiKey, ""), "");
        assert_eq!(masked_value(Field::Model, "qwen3"), "qwen3");
        assert_eq!(
            config_value_view(Field::ApiKey, "a", 1, 20),
            config_value_view(Field::ApiKey, "a much longer secret", 20, 20),
            "the masked caret must not reveal the credential's length"
        );
    }

    #[test]
    fn composer_layout_wraps_and_bounds_height() {
        let mut app = App::new();
        app.set_input("one\ntwo\nthree".to_string());
        let lines = input_lines(&app.input, 5);
        assert_eq!(
            lines
                .iter()
                .map(|line| line.text.as_str())
                .collect::<Vec<_>>(),
            ["one", "two", "three"]
        );
        assert_eq!(input_height(&app, 7), 5, "three inner rows plus borders");

        app.set_input(
            (0..10)
                .map(|n| n.to_string())
                .collect::<Vec<_>>()
                .join("\n"),
        );
        assert_eq!(input_height(&app, 100), 8, "six inner rows is the cap");

        app.set_input("abcd".to_string());
        app.move_input_caret(true);
        let lines = input_lines(&app.input, 3);
        let (row, column) = input_cursor(&app.input, &lines, app.input_caret());
        assert_eq!((row, column), (1, 0), "the caret moves to the wrapped row");
        assert!(input_window(lines.len(), 1, row).contains(&row));
    }

    #[test]
    fn config_value_window_follows_the_caret() {
        assert_eq!(value_window("abcdef", 6, 3), ("def".to_string(), 2));
        assert_eq!(value_window("abcdef", 3, 3), ("bcd".to_string(), 2));
        assert_eq!(value_window("abcdef", 4, 3), ("cde".to_string(), 2));
        assert_eq!(value_window("abc", 3, 10), ("abc".to_string(), 3));
        assert_eq!(value_window("abc", 1, 0), (String::new(), 0));
        assert_eq!(value_window("a漢b", 5, 2), ("b".to_string(), 1));
        assert_eq!(value_window("a漢b", 2, 10), ("a漢b".to_string(), 1));
    }

    #[test]
    fn input_window_keeps_the_caret_visible() {
        assert_eq!(input_window(10, 3, 0), 0..3);
        assert_eq!(input_window(10, 3, 5), 3..6);
        assert_eq!(input_window(10, 3, 9), 7..10);
        assert_eq!(input_window(2, 3, 1), 0..2);
        assert_eq!(input_window(10, 0, 5), 0..0);
    }

    /// Draw a frame of the given size, hand it to `body`, and hand back the cells.
    /// The portrait is drawn straight into a frame here rather than through
    /// [`render`], because what is being pinned down is where it lands in an area —
    /// and the history's own area is a layout detail that would only blur that.
    fn drawn(width: u16, height: u16, body: impl FnOnce(&mut Frame)) -> Buffer {
        let mut terminal =
            Terminal::new(TestBackend::new(width, height)).expect("a test terminal builds");
        terminal
            .draw(|frame| body(frame))
            .expect("a test backend never fails to draw");
        terminal.backend().buffer().clone()
    }

    fn symbol_at(buffer: &Buffer, x: u16, y: u16) -> String {
        buffer[(x, y)].symbol().to_string()
    }

    /// Opaque white art, square in its own pixels, at the smallest grid that still
    /// reads: every cell of it is the darkest band.
    fn solid_square() -> Portrait {
        Portrait::solid(8, 8, 8, 8, 255, 255)
    }

    #[test]
    fn the_portrait_anchors_to_the_bottom_right_of_its_area() {
        let buffer = drawn(30, 10, |frame| {
            render_portrait(
                frame,
                &solid_square(),
                frame.area(),
                PortraitMode::Blocks,
                PortraitAnchor::Right,
            );
        });

        // A square in cells twice as tall as they are wide takes twice as many columns
        // as rows: twenty columns across ten rows, whose physical shape is (20/10)/2 = 1
        // — the art's own. It closes on the area's corner and leaves ten columns blank.
        assert_eq!(
            symbol_at(&buffer, 29, 9),
            "█",
            "the area's corner is its own"
        );
        assert_eq!(
            symbol_at(&buffer, 10, 9),
            "█",
            "and it runs left from there"
        );
        assert_eq!(
            symbol_at(&buffer, 9, 9),
            " ",
            "twenty columns is the fit, no more"
        );
        assert_eq!(symbol_at(&buffer, 29, 0), "█", "and it reaches the top row");
        assert_eq!(
            symbol_at(&buffer, 9, 0),
            " ",
            "the column beside it stays blank"
        );
    }

    #[test]
    fn a_narrow_area_narrows_the_portrait_without_warping_it() {
        let buffer = drawn(6, 30, |frame| {
            render_portrait(
                frame,
                &solid_square(),
                frame.area(),
                PortraitMode::Blocks,
                PortraitAnchor::Right,
            );
        });

        // The same art in an area five times taller than wide: the width is the limit,
        // so the height gives way rather than the ratio — six columns wide and three
        // rows tall, which is (6/3)/2 = 1, the square's own shape at the cell's
        // two-to-one. The old relation would have drawn thirty rows here.
        assert_eq!(
            symbol_at(&buffer, 5, 29),
            "█",
            "still closing on the corner"
        );
        assert_eq!(symbol_at(&buffer, 5, 27), "█", "three rows up");
        assert_eq!(symbol_at(&buffer, 5, 26), " ", "and no further");
        assert_eq!(symbol_at(&buffer, 0, 29), "█", "the whole width is used");
    }

    #[test]
    fn the_portrait_leaves_every_letter_it_lands_on_alone() {
        let buffer = drawn(20, 10, |frame| {
            // A line laid across the bottom row, straight through the columns the
            // portrait would otherwise take.
            frame
                .buffer_mut()
                .set_string(0, 9, "the answer is here", Style::new());
            render_portrait(
                frame,
                &solid_square(),
                frame.area(),
                PortraitMode::Blocks,
                PortraitAnchor::Right,
            );
        });

        let bottom: String = (0..20).map(|x| symbol_at(&buffer, x, 9)).collect();
        // The fit covers all twenty columns here, so every blank on the line is fair
        // ground for the watermark: the three between the words and the two past the end
        // all became art, and none of the eighteen letters did.
        assert_eq!(
            bottom, "the█answer█is█here██",
            "the words keep their letters; only the blanks became art",
        );
    }

    /// Opaque white art as the bytes a card carries, so the persona is composed exactly
    /// the way the picker composes it.
    fn solid_art() -> Vec<u8> {
        let mut out = Vec::new();
        let mut encoder = png::Encoder::new(&mut out, 8, 8);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().expect("a header is written");
        writer
            .write_image_data(&[255; 8 * 8 * 4])
            .expect("the pixels are written");
        writer.finish().expect("the file is closed");
        out
    }

    #[test]
    fn a_picked_card_with_art_is_watermarked_behind_the_history() {
        let mut with_art = card("Solo");
        with_art.art = Some(solid_art());

        let mut app = App::new();
        app.open_characters(vec![with_art]);
        app.character_move(Direction::Down);
        assert!(app.pick_character());
        app.push_message(Role::User, "hi");

        let buffer = drawn(100, 30, |frame| render(&app, frame, Instant::now()));

        // At this size the text column runs from (1,1) to (97,24): the border takes the
        // outer ring of the history box and the bar keeps the last inner column. A square
        // in cells twice as tall as wide takes twice as many columns as rows — 48 of
        // those 97 — leaving the left half of the column to the words.
        assert_eq!(
            symbol_at(&buffer, 97, 24),
            "⣿",
            "opaque white fills every dot of the watermark's corner cell"
        );
        assert_eq!(
            symbol_at(&buffer, 50, 1),
            "⣿",
            "forty-eight columns wide, up to the top row"
        );
        assert_eq!(symbol_at(&buffer, 49, 24), " ", "and no further left");
        assert_eq!(
            symbol_at(&buffer, 98, 24),
            " ",
            "the column the bar keeps is never art"
        );
    }

    #[test]
    fn the_committed_portrait_mode_decides_what_the_history_carries() {
        let mut with_art = card("Solo");
        with_art.art = Some(solid_art());

        let mut app = App::new();
        app.open_characters(vec![with_art]);
        app.character_move(Direction::Down);
        assert!(app.pick_character());

        let braille = drawn(100, 30, |frame| render(&app, frame, Instant::now()));
        assert_eq!(
            symbol_at(&braille, 97, 24),
            "⣿",
            "a run that set nothing draws braille dots"
        );

        app.set_config(Config {
            portrait: PortraitMode::Blocks,
            ..Config::default()
        });
        let blocks = drawn(100, 30, |frame| render(&app, frame, Instant::now()));
        assert_eq!(
            symbol_at(&blocks, 97, 24),
            "█",
            "blocks keeps the watermark this app drew before braille"
        );

        app.set_config(Config {
            portrait: PortraitMode::Off,
            ..Config::default()
        });
        let off = drawn(100, 30, |frame| render(&app, frame, Instant::now()));
        assert_eq!(symbol_at(&off, 97, 24), " ", "off draws no picture at all");
    }

    /// Every row of a drawn screen as text, blanks included, so a row's index is its
    /// y and a test can ask both what a popup shows and how tall its frame was.
    fn screen_rows(buffer: &Buffer, width: u16, height: u16) -> Vec<String> {
        (0..height)
            .map(|y| {
                (0..width)
                    .map(|x| buffer[(x, y)].symbol())
                    .collect::<String>()
                    .trim_end()
                    .to_owned()
            })
            .collect()
    }

    /// The row a drawn screen first shows `needle` on.
    fn row_holding(rows: &[String], needle: &str) -> usize {
        rows.iter()
            .position(|row| row.contains(needle))
            .unwrap_or_else(|| panic!("no row holds {needle:?}"))
    }

    /// Opaque mid-tone art in the same shape as [`solid_square`], so a cell two
    /// portraits both reach says whose glyph is in it.
    fn mid_square() -> Portrait {
        Portrait::solid(8, 8, 8, 8, 160, 255)
    }

    #[test]
    fn two_portraits_take_opposite_corners_and_the_character_keeps_contested_cells() {
        let buffer = drawn(21, 6, |frame| {
            let text = frame.area();
            render_portrait(
                frame,
                &solid_square(),
                text,
                PortraitMode::Blocks,
                PortraitAnchor::Right,
            );
            render_portrait(
                frame,
                &mid_square(),
                left_band(text),
                PortraitMode::Blocks,
                PortraitAnchor::Left,
            );
        });

        assert_eq!(
            symbol_at(&buffer, 20, 5),
            "█",
            "the character's picture still closes on the right"
        );
        assert_eq!(
            symbol_at(&buffer, 0, 5),
            "▓",
            "the user's own closes on the left edge"
        );
        assert_eq!(
            symbol_at(&buffer, 9, 5),
            "█",
            "the column both reached keeps the glyph painted first"
        );
        assert_eq!(
            symbol_at(&buffer, 8, 5),
            "▓",
            "and the user keeps the ground the character left free"
        );
    }

    #[test]
    fn a_band_too_narrow_for_one_cell_draws_no_user_picture() {
        let buffer = drawn(21, 6, |frame| {
            let text = frame.area();
            render_portrait(
                frame,
                &mid_square(),
                Rect::new(text.x, text.y, 1, text.height),
                PortraitMode::Blocks,
                PortraitAnchor::Left,
            );
        });

        assert!(
            (0..6).all(|y| (0..21).all(|x| symbol_at(&buffer, x, y) == " ")),
            "a band that cannot hold one cell asks for no picture, leaving the column to the character"
        );
    }

    #[test]
    fn a_picked_card_without_art_draws_no_watermark() {
        let mut app = App::new();
        app.open_characters(vec![card("Solo")]);
        app.character_move(Direction::Down);
        assert!(app.pick_character());

        let buffer = drawn(100, 30, |frame| render(&app, frame, Instant::now()));
        assert_eq!(symbol_at(&buffer, 97, 24), " ", "no art, no watermark");
    }

    /// Whole-screen snapshots: each screen's shape at a pinned size, held in a file
    /// under `src/snapshots/`.
    ///
    /// The tests outside this module name the bytes they expect, one line or one cell
    /// at a time; what none of them pins is the shape those lines make — where a
    /// wrapped turn lands, whether a popup still fits the area it was given, how the
    /// footer pads itself, and whether the Spanish table's longer strings re-fit the
    /// box that holds them. Shape is what a snapshot holds, and shape is what a copy
    /// change or a widget change breaks silently.
    ///
    /// Three rules keep the set reviewable:
    ///
    /// - the size and the locale are pinned, and are part of each snapshot's name, so
    ///   a diff says which screen and which setting moved. Every test names its own
    ///   [`Lang`], because the default `Lang::Auto` resolves through the environment
    ///   locale and no snapshot may follow the machine that ran it;
    /// - only cell symbols, never styles, for the reason Cargo.toml gives. One style
    ///   does carry information: the row a popup has selected, which no glyph marks.
    ///   [`reversed_row`] asserts that one style directly instead of painting it into
    ///   every snapshot;
    /// - no screen that has measured anything, so the injected `now` cannot reach the
    ///   frame. [`screen_text`] asserts that away rather than trusting its caller.
    mod screens {
        use super::*;

        use crate::lang::Lang;
        use insta::assert_snapshot;
        use ratatui::style::Modifier;

        /// The default configuration with its locale pinned. The names on screen are
        /// the `Config` defaults, so these snapshots track the shipped defaults too:
        /// change `DEFAULT_MODEL` and one of them goes red on purpose.
        fn app_in(language: Lang) -> App {
            let mut app = App::new();
            app.set_config(Config {
                language,
                ..Config::default()
            });
            app
        }

        /// A whole screen drawn at a pinned size and handed back as committed text:
        /// each row's cell symbols, trailing blanks trimmed, rows joined by newlines.
        ///
        /// The clock is read here and argued away in the same breath: a screen holding
        /// a live or settled rate would freeze a duration no two runs share, and the
        /// snapshot would then fail for a reason that has nothing to do with the UI.
        fn screen_text(app: &App, width: u16, height: u16) -> String {
            let now = Instant::now();
            assert!(
                app.live_tps(now).is_none()
                    && app.last_tps().is_none()
                    && app.session_tps().is_none()
                    && app.prompt_cache().is_none()
                    && app.last_total_tokens().is_none(),
                "a snapshot may not hold a readout that measures anything"
            );
            let buffer = drawn(width, height, |frame| render(app, frame, now));
            (0..height)
                .map(|y| {
                    (0..width)
                        .map(|x| buffer[(x, y)].symbol())
                        .collect::<String>()
                        .trim_end()
                        .to_owned()
                })
                .collect::<Vec<String>>()
                .join("\n")
        }

        /// The one thing a symbol-only snapshot cannot see: which row a popup has
        /// selected. Both popups mark it with `theme::chrome().reversed()` and no glyph
        /// at all, so that single style is asserted here rather than coloured into every
        /// snapshot. Returns the marked row's index and its text, as drawn.
        fn reversed_row(buffer: &Buffer, width: u16, height: u16) -> (u16, String) {
            let rows: Vec<u16> = (0..height)
                .filter(|y| {
                    (0..width).any(|x| buffer[(x, *y)].modifier.contains(Modifier::REVERSED))
                })
                .collect();
            assert_eq!(
                rows.len(),
                1,
                "exactly one row may wear the selection style"
            );
            let y = rows[0];
            (
                y,
                (0..width)
                    .map(|x| buffer[(x, y)].symbol())
                    .collect::<String>(),
            )
        }

        #[test]
        fn a_popup_reverses_the_row_it_selected_and_nothing_else() {
            let mut app = app_in(Lang::EnUs);
            app.open_characters(vec![detailed_card()]);
            app.character_move(Direction::Down);
            assert!(
                !app.pick_character(),
                "a card that offers scenarios steps to that list instead of committing"
            );
            app.character_move(Direction::Down);
            app.character_move(Direction::Down);
            let buffer = drawn(100, 30, |frame| render(&app, frame, Instant::now()));
            let (_, row) = reversed_row(&buffer, 100, 30);
            assert!(
                row.contains("The heart-tree is dying."),
                "the scenario the caret reached is the reversed one: {row}"
            );
            assert!(!row.contains("(none)"), "an unselected row stays unstyled");

            let mut configured = app_in(Lang::EnUs);
            configured.open_config();
            configured.config_move(Direction::Down);
            let buffer = drawn(100, 30, |frame| render(&configured, frame, Instant::now()));
            let (_, row) = reversed_row(&buffer, 100, 30);
            assert!(
                row.contains("Model"),
                "the field the caret reached is the reversed one: {row}"
            );
        }

        #[test]
        fn the_configuration_screen_of_a_me_card_closes_one_row_earlier() {
            let mut app = app_in(Lang::EnUs);
            app.set_self_card(Some(detailed_card()));
            app.open_config();
            assert_snapshot!("config_me_en_us_100x30", screen_text(&app, 100, 30));
        }

        /// Both watermarks on one screen, from a card this project ships: the character's
        /// on the right exactly as it has always been, the user's own on the left, and
        /// every cell they both reach wearing the character's dots. The same card stands
        /// in on both sides because it is the only art this repository carries, and its
        /// greeting is its own — the picker steps are the card's, not a fixture's.
        #[test]
        fn both_portraits_stand_opposite_each_other() {
            let chef =
                crate::character::load_character(std::path::Path::new("characters/Chef.json"))
                    .expect("the shipped card loads");
            let mut app = app_in(Lang::EnUs);
            app.set_self_card(Some(chef.clone()));
            app.open_characters(vec![chef]);
            app.character_move(Direction::Down);
            assert!(!app.pick_character(), "the card steps to its scenario");
            assert!(!app.pick_character(), "the scenario steps to its greetings");
            assert!(app.pick_character(), "a greeting commits the card");
            assert!(app.persona_portrait().is_some(), "the character has art");
            assert!(app.self_portrait().is_some(), "and so does the Me card");
            assert_snapshot!("portraits_en_us_100x30", screen_text(&app, 100, 30));
        }

        #[test]
        fn an_empty_chat_screen_shows_what_it_cannot_yet_measure() {
            let app = app_in(Lang::EnUs);
            assert_snapshot!("chat_en_us_100x30", screen_text(&app, 100, 30));
        }

        #[test]
        fn an_empty_chat_screen_speaks_spanish() {
            let app = app_in(Lang::EsMx);
            assert_snapshot!("chat_es_mx_100x30", screen_text(&app, 100, 30));
        }

        #[test]
        fn a_pair_of_long_turns_wraps_inside_the_history() {
            let mut app = app_in(Lang::EnUs);
            app.push_message(
                Role::User,
                "What should I cook with the four eggs, the half bag of flour and the \
                 lemon that has been on the counter since Sunday?",
            );
            app.push_message(
                Role::Agent,
                "A lemon curd first: beat the eggs with the sugar, stir in the flour, then \
                 work in the juice and the zest over a low heat until it coats a spoon. \
                 Turn the rest of the flour into pancakes for tomorrow morning.",
            );
            assert_snapshot!("chat_turns_en_us_100x30", screen_text(&app, 100, 30));
        }

        #[test]
        fn a_pair_of_long_turns_rewraps_at_forty_columns_in_spanish() {
            let mut app = app_in(Lang::EsMx);
            app.push_message(
                Role::User,
                "¿Qué cocino con los cuatro huevos, la harina abierta y el limón de la \
                 encimera?",
            );
            app.push_message(
                Role::Agent,
                "Primero una crema de limón: bate los huevos con el azúcar, incorpora la \
                 harina y por fin el jugo y la ralladura, a fuego lento hasta que cubra \
                 la cuchara.",
            );
            assert_snapshot!("chat_turns_es_mx_40x20", screen_text(&app, 40, 20));
        }

        #[test]
        fn the_configuration_popup_lists_every_field() {
            let mut app = app_in(Lang::EnUs);
            app.open_config();
            assert_snapshot!("config_en_us_100x30", screen_text(&app, 100, 30));
        }

        #[test]
        fn the_configuration_popup_clamps_to_a_small_screen() {
            let mut app = app_in(Lang::EsMx);
            app.open_config();
            assert_snapshot!("config_es_mx_40x20", screen_text(&app, 40, 20));
        }

        #[test]
        fn the_picker_asks_which_scenario_to_play() {
            let mut app = app_in(Lang::EnUs);
            app.open_characters(vec![detailed_card()]);
            app.character_move(Direction::Down);
            assert!(
                !app.pick_character(),
                "a card that offers scenarios steps to that list instead of committing"
            );
            assert_snapshot!("picker_scenario_en_us_100x30", screen_text(&app, 100, 30));
        }

        #[test]
        fn the_persona_screen_shows_the_card_in_play_as_a_shape() {
            let mut app = app_in(Lang::EnUs);
            pick_first_scenario(&mut app);
            app.open_persona();
            assert_snapshot!("persona_en_us_100x30", screen_text(&app, 100, 30));
        }

        #[test]
        fn the_help_screen_lists_every_binding() {
            let mut app = app_in(Lang::EnUs);
            app.open_help();
            assert_snapshot!("help_en_us_100x30", screen_text(&app, 100, 30));
        }

        #[test]
        fn the_help_screen_lists_every_binding_in_spanish() {
            let mut app = app_in(Lang::EsMx);
            app.open_help();
            assert_snapshot!("help_es_mx_100x30", screen_text(&app, 100, 30));
        }
    }
}
