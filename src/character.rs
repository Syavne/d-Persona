//! Character cards: TavernCard files, Markdown personas, and the persona prompt they
//! compose.
//!
//! A card is a `.json` file, or a `.png` carrying the same JSON base64-encoded in a
//! `tEXt` chunk. Both shapes the spec family uses are read: the V2 envelope, whose
//! fields live under `data`, and the older flat V1 card, where the same field names
//! sit at the top level. A field that is missing or null reads as empty rather than
//! failing the card.
//!
//! Of the V2 fields this module reads only the ones the app has somewhere to put:
//! `name`, `description`, `personality`, `scenario`, `first_mes`,
//! `alternate_greetings`, and the card's instructions — `system_prompt`, which is the
//! spec's name for them, with the pre-V2 `system_notes` answering for cards written
//! before it, since a card that writes both is a card whose author meant the newer
//! one. `post_history_instructions` is a separate field the standard defines for its
//! own reasons: a card can ask for brevity there without spending its persona on it.
//! This module reads it as its own field; d-persona puts it last in the one leading
//! system message of every request rather than placing it after the transcript. The
//! picture rides in `extensions.art`, where the spec puts application keys, or in a
//! top-level `art` on the cards this project wrote before it adopted the spec. What is
//! deliberately not read is the rest of the envelope: `mes_example`, `character_book`,
//! `tags`, `creator`, `creator_notes`, `character_version`. Each is a feature the app
//! does not have or a fact about the card rather than a voice it speaks with, and
//! parsing a field nothing consumes only teaches a card author that it mattered.
//!
//! A `.md` card is the hand-written shape of the same thing: the Markdown body is the
//! whole personality, the name is the file stem rather than a field, and no scenario
//! comes with it, so the picker commits it as it stands. The body reaches the model as
//! written — Markdown and all — trimmed only at its ends.
//!
//! [`scan_characters`] turns a directory into a [`CardScan`]. One file wins per stem —
//! the same card exported by SillyTavern exists as both a `.json` and a `.png`, and
//! listing both would show one character twice — and the `Me` card (`Me.png`,
//! `Me.json` or `Me.md`) comes back as `self_card` rather than joining the list, because
//! it says who is talking to the character instead of being a character to talk to.
//!
//! The scenario is the one field real cards scatter. Some put it in the `scenario`
//! field, others bury a `Scenario:` clause inside the description's bracket line, so
//! [`extract_scenarios`] harvests both and hands the caller an ordered, deduplicated
//! list. A `scenario` field is one scenario unless the card separates several with
//! `<BR>`; its own newlines belong to that one scenario. This module only reads and
//! composes; a card it cannot parse is an error the caller decides what to do about.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use base64::Engine as _;
use base64::engine::general_purpose::{STANDARD, STANDARD_NO_PAD};

/// Failure reading or decoding a card. The module never reports one; the caller
/// decides whether a bad card is a notice or simply skipped.
#[derive(Debug, thiserror::Error)]
pub enum CardError {
    #[error("not a PNG file")]
    NotPng,
    #[error("PNG carries no character card chunk")]
    NoCardChunk,
    #[error("character card chunk is not valid base64")]
    Base64,
    #[error("character card JSON is invalid: {0}")]
    Json(String),
    #[error("JSON is not a character card")]
    NotACard,
    #[error("Markdown character has no persona text")]
    EmptyMarkdown,
    #[error("cannot read card file: {0}")]
    Io(#[from] std::io::Error),
    #[error("character card chunk is not valid UTF-8")]
    Utf8,
}

/// The text fields a card carries, and the picture it carries with them, before the
/// file-stem fallback and the scenario harvest that turn them into a [`Character`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CardFields {
    pub name: String,
    pub description: String,
    pub personality: String,
    pub scenario: String,
    /// Resolved card instructions: V2's `system_prompt` when it holds something,
    /// otherwise the legacy `system_notes` a pre-V2 card writes.
    pub system_notes: String,
    /// V2 `post_history_instructions`: the card's ask for how the agent should reply,
    /// kept apart from the persona because it does its work at the end of the prompt,
    /// closest to the point of generation.
    pub post_history: String,
    /// V2 `first_mes`: the card's own opening message.
    pub first_mes: String,
    /// V2 `alternate_greetings`: the extra openings, blanks and repeats dropped.
    pub greetings: Vec<String>,
    /// The `art` field decoded from base64, `None` when the card names no picture or
    /// names one that will not decode. Not a text field: these are the bytes a
    /// portrait is later reduced from, and a corrupt one costs the card nothing.
    pub art: Option<Vec<u8>>,
}

/// A character as the app wants it: the card's text, its scenarios, the art it
/// carries, and where it came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Character {
    /// Card name; an empty card name falls back to the file stem.
    pub name: String,
    pub path: PathBuf,
    /// Scenario entries harvested from the card, in card order and deduplicated; a
    /// card with no scenario yields none.
    pub scenarios: Vec<String>,
    pub description: String,
    pub personality: String,
    pub system_notes: String,
    /// The card's post-history instructions, V2's `post_history_instructions`; empty
    /// for a card that writes none and for a Markdown persona, whose body is the whole
    /// prompt. It stays its own string rather than merging into `system_notes` — the
    /// two are fields a card author writes separately — so the F4 persona screen can
    /// show it as its own section and the request can place it last.
    pub post_history: String,
    /// The card's own opening message, V2's `first_mes`; empty for a card that writes
    /// no opening and for a Markdown persona, which has nothing to open with.
    pub first_mes: String,
    /// The card's extra openings, in card order and already stripped of blanks,
    /// repeats, and anything that is just its `first_mes` again. `first_mes` is the
    /// default the card opens with and these are the alternatives offered beside it;
    /// a Markdown persona offers none.
    pub greetings: Vec<String>,
    /// PNG bytes this card's portrait can be decoded from: the card file itself when
    /// it is a `.png`, the `art` field when it is a `.json`, and nothing at all for a
    /// Markdown persona, which has no picture to show. Carried as bytes rather than
    /// as a decoded portrait because this module reads and never reduces; the
    /// reduction is `crate::portrait`'s.
    pub art: Option<Vec<u8>>,
}

impl Character {
    /// The persona system prompt: who the agent is playing, then the card's text,
    /// then the chosen scenario when one is picked. Blank sections contribute no
    /// line, so a sparse card still reads as a clean paragraph block.
    #[must_use]
    pub fn system_prompt(&self, scenario: Option<&str>) -> String {
        let mut prompt = format!("You are {}.", self.name);
        if !self.description.trim().is_empty() {
            prompt.push('\n');
            prompt.push_str(&self.description);
        }
        if !self.personality.trim().is_empty() {
            prompt.push_str("\nPersonality: ");
            prompt.push_str(&self.personality);
        }
        if !self.system_notes.trim().is_empty() {
            prompt.push('\n');
            prompt.push_str(&self.system_notes);
        }
        match scenario {
            Some(scenario) if !scenario.trim().is_empty() => {
                prompt.push_str("\nScenario: ");
                prompt.push_str(scenario.trim());
            }
            _ => {}
        }
        prompt
    }

    /// Every opening this card offers, in the order the picker lists them: the card's
    /// own `first_mes` when it writes one, then its alternate openings. A card that
    /// writes no `first_mes` offers only its alternates, and a Markdown persona offers
    /// nothing.
    ///
    /// The list is the opening step's rows exactly, so its length is the step's row
    /// count: the card's own opening is a row like any other, not a label standing in
    /// for one. Nothing here has to drop a blank — [`string_array_field`] already
    /// dropped the blanks among the alternates, and a blank `first_mes` is a card that
    /// wrote no opening at all.
    #[must_use]
    pub fn openings(&self) -> Vec<&str> {
        let mut openings: Vec<&str> = Vec::with_capacity(self.greetings.len() + 1);
        if !self.first_mes.trim().is_empty() {
            openings.push(self.first_mes.as_str());
        }
        openings.extend(self.greetings.iter().map(String::as_str));
        openings
    }

    /// Build the character a Markdown card describes. The file stem is the name
    /// because there is no name field to fall back from, and the scenarios stay empty
    /// because a Markdown persona carries no scenario to choose between.
    ///
    /// The body goes to the description — the one section [`Character::system_prompt`]
    /// emits without a label of its own, where a `Personality: ` prefix over a
    /// multi-paragraph document would read wrong — and otherwise verbatim: the model
    /// is meant to see the Markdown.
    ///
    /// # Errors
    /// [`CardError::EmptyMarkdown`] when the body is blank, which is a file that is
    /// not a character rather than a sparse one.
    fn from_markdown(text: &str, path: PathBuf) -> Result<Self, CardError> {
        let body = text.trim();
        if body.is_empty() {
            return Err(CardError::EmptyMarkdown);
        }
        Ok(Self {
            name: file_stem(&path),
            path,
            scenarios: Vec::new(),
            description: body.to_string(),
            personality: String::new(),
            system_notes: String::new(),
            // A Markdown body is the whole prompt: the standard gives it no field to
            // carry reply instructions apart from the persona, so there is none here.
            post_history: String::new(),
            // A Markdown persona is text all the way down: there is no picture in the
            // file and no field naming one, so there is nothing to hang a portrait on,
            // and no opening message to offer — the body is the whole persona.
            art: None,
            first_mes: String::new(),
            greetings: Vec::new(),
        })
    }

    /// Build the character from a card's fields, falling back to `path`'s file stem
    /// when the card names nobody.
    fn assembled(fields: CardFields, path: PathBuf) -> Self {
        let name = if fields.name.trim().is_empty() {
            file_stem(&path)
        } else {
            fields.name
        };
        Self {
            name,
            scenarios: extract_scenarios(&fields.scenario, &fields.description),
            path,
            description: fields.description,
            personality: fields.personality,
            system_notes: fields.system_notes,
            post_history: fields.post_history,
            first_mes: fields.first_mes,
            greetings: fields.greetings,
            art: fields.art,
        }
    }
}

/// Maximum bytes read from one character card before it is rejected.
pub const MAX_CARD_BYTES: usize = 16 * 1024 * 1024;

/// The eight bytes every PNG starts with.
const PNG_SIGNATURE: &[u8] = b"\x89PNG\r\n\x1a\n";
/// Chunk header sizes: the big-endian data length, the four-letter type, the CRC.
const LENGTH_BYTES: usize = 4;
const TYPE_BYTES: usize = 4;
const CRC_BYTES: usize = 4;
/// The `tEXt` keyword the V2 spec names, and the one some encoders write instead.
const CARD_KEYWORD: &[u8] = b"chara";
const CARD_KEYWORD_ALT: &[u8] = b"ccv3";
/// The marker a description's bracket line introduces a scenario with.
const SCENARIO_MARK: &[u8] = b"scenario:";
/// The markup card text uses for a line break that is not a newline.
const BREAK_MARK: &[u8] = b"<br>";

/// Parse card JSON in either shape: the V2 envelope reads its fields from `data`,
/// a flat V1 card from the top level.
///
/// The envelope wins when it carries a card field; a `data` object that holds none
/// falls back to the top level, where real-world V2 cards also keep the flat names. A
/// JSON object with no card field at all is not a card, so a directory's stray `.json`
/// is reported rather than listed as a nameless character.
///
/// # Errors
/// [`CardError::Json`] when `text` is not JSON at all, [`CardError::NotACard`] when it
/// is JSON but carries none of the fields a card is made of.
pub fn parse_card_json(text: &str) -> Result<CardFields, CardError> {
    let value: serde_json::Value =
        serde_json::from_str(text).map_err(|error| CardError::Json(error.to_string()))?;
    let card = match value.get("data") {
        Some(data) if looks_like_card(data) => data,
        _ => &value,
    };
    if !looks_like_card(card) {
        return Err(CardError::NotACard);
    }
    Ok(CardFields {
        name: text_field(card, "name"),
        description: text_field(card, "description"),
        personality: text_field(card, "personality"),
        scenario: text_field(card, "scenario"),
        system_notes: notes_field(card),
        post_history: text_field(card, "post_history_instructions"),
        first_mes: text_field(card, "first_mes"),
        greetings: string_array_field(card, "alternate_greetings"),
        art: art_field(card),
    })
}

/// The field names a card can carry. A card may write any of them empty — a sparse card
/// is still a card — but an object that writes none of them is not a card at all.
const CARD_FIELDS: [&str; 10] = [
    "name",
    "description",
    "personality",
    "scenario",
    "first_mes",
    "system_prompt",
    "system_notes",
    "post_history_instructions",
    "alternate_greetings",
    "art",
];

/// Whether `card` is the object of a card: it writes one field a card can carry, or an
/// `extensions.art` picture where the standard puts application keys.
#[must_use]
fn looks_like_card(card: &serde_json::Value) -> bool {
    CARD_FIELDS.iter().any(|key| card.get(*key).is_some())
        || card
            .get("extensions")
            .is_some_and(|extensions| extensions.get("art").is_some())
}

/// Read one card field: a string as it stands, anything else — missing, null, a
/// number — as empty.
#[must_use]
fn text_field(card: &serde_json::Value, key: &str) -> String {
    match card.get(key) {
        Some(serde_json::Value::String(text)) => text.clone(),
        _ => String::new(),
    }
}

/// Read the card's instructions from whichever of the two spec names it writes them
/// under: the V2 `system_prompt` wins, and the pre-V2 `system_notes` answers only when
/// no `system_prompt` is there to win. A field that is missing, null, or blank counts
/// as absent, so a card that clears the newer name still gets its older text.
#[must_use]
fn notes_field(card: &serde_json::Value) -> String {
    // The order is the precedence, and a blank field is a field the card never wrote,
    // so it never wins its turn: a card that clears `system_prompt` still reads the
    // `system_notes` it left behind, and one that writes nothing reads empty.
    ["system_prompt", "system_notes"]
        .iter()
        .map(|key| text_field(card, key))
        .find(|text| !text.trim().is_empty())
        .unwrap_or_default()
}

/// Read a card field that is an array of strings, dropping what a card leaves behind:
/// a missing key or a non-array yields nothing at all, a non-string element and an
/// element blank once trimmed each contribute nothing, and a repeat of an earlier
/// element collapses to the first — compared on the untrimmed strings, since that is
/// the text a card actually repeats. The entry equal to the card's own `first_mes` is
/// dropped too, because an opening is never an alternative to itself.
#[must_use]
fn string_array_field(card: &serde_json::Value, key: &str) -> Vec<String> {
    let opening = text_field(card, "first_mes");
    let mut entries: Vec<String> = Vec::new();
    if let Some(serde_json::Value::Array(items)) = card.get(key) {
        for item in items {
            let serde_json::Value::String(text) = item else {
                continue;
            };
            if text.trim().is_empty() || text == &opening || entries.contains(text) {
                continue;
            }
            entries.push(text.clone());
        }
    }
    entries
}

/// Read one card field as base64 picture bytes, with the same padded-then-unpadded
/// fallback the PNG card chunk itself gets.
///
/// A field that is missing, is not a string, or is a string that is not base64 is
/// simply no art: the picture is the card's decoration, and a card whose picture is
/// corrupt is still the character its text describes.
fn art_field(card: &serde_json::Value) -> Option<Vec<u8>> {
    // The V2 spec namespaces application-specific keys under `extensions`, so a
    // compliant card keeps its picture there; the top-level spelling is what this
    // project's own pre-V2 cards wrote, and it stays readable so those cards do not
    // lose the picture they shipped with.
    base64_art(
        card.get("extensions")
            .and_then(|extensions| extensions.get("art")),
    )
    .or_else(|| base64_art(card.get("art")))
}

/// One art value's bytes, or `None` when the value is absent, is not a string, or is
/// a string that will not decode.
fn base64_art(value: Option<&serde_json::Value>) -> Option<Vec<u8>> {
    let encoded = match value {
        Some(serde_json::Value::String(text)) => text,
        _ => return None,
    };
    STANDARD
        .decode(encoded)
        .or_else(|_| STANDARD_NO_PAD.decode(encoded))
        .ok()
}

/// Recover the card JSON embedded in a PNG's `chara` `tEXt` chunk, accepting the
/// `ccv3` keyword when no `chara` chunk is present.
///
/// Only the chunk framing is walked; the image data is never decoded, so a card of
/// any size costs the same as its JSON.
///
/// # Errors
/// [`CardError::NotPng`] when the signature is missing, [`CardError::NoCardChunk`]
/// when the file carries no card chunk, [`CardError::Base64`] and
/// [`CardError::Utf8`] when the chunk holds something other than encoded JSON text.
pub fn card_json_from_png(bytes: &[u8]) -> Result<String, CardError> {
    let Some(body) = bytes.strip_prefix(PNG_SIGNATURE) else {
        return Err(CardError::NotPng);
    };
    // `chara` is the keyword the spec names; `ccv3` is what some encoders write
    // instead, so it is held as the fallback and used only when `chara` is absent or
    // unreadable.
    let mut fallback: Option<&[u8]> = None;
    // A `chara` chunk that will not decode is held until the walk ends, so a card that
    // also carries a readable `ccv3` chunk still loads.
    let mut chara_error: Option<CardError> = None;
    let mut rest = body;

    while let Some((length_bytes, after_length)) = split_first(rest, LENGTH_BYTES) {
        // A length too large for a `usize` cannot fit the file either, so the walk stops.
        let length = usize::try_from(u32::from_be_bytes([
            length_bytes[0],
            length_bytes[1],
            length_bytes[2],
            length_bytes[3],
        ]))
        .unwrap_or(usize::MAX);
        // A declared length past the end of the file stops the walk: the chunk is
        // truncated, and a card that cannot be framed is a card that is not there.
        let Some((type_and_data, after_data)) =
            split_first(after_length, length.saturating_add(TYPE_BYTES))
        else {
            break;
        };
        let (chunk_type, data) = type_and_data.split_at(TYPE_BYTES);
        // The CRC is deliberately not verified: a corrupt card then surfaces as the
        // parse error it really is instead of a second error kind, and skipping the
        // check keeps a checksum crate out of the frozen dependency list.
        let Some((_, after_crc)) = split_first(after_data, CRC_BYTES) else {
            break;
        };

        if chunk_type == b"tEXt"
            && let Some((keyword, value)) = text_chunk_fields(data)
        {
            if keyword == CARD_KEYWORD {
                match card_text_from_base64(value) {
                    Ok(text) => return Ok(text),
                    Err(error) => {
                        if chara_error.is_none() {
                            chara_error = Some(error);
                        }
                    }
                }
            }
            if keyword == CARD_KEYWORD_ALT && fallback.is_none() {
                fallback = Some(value);
            }
        }
        if chunk_type == b"IEND" {
            break;
        }
        rest = after_crc;
    }

    if let Some(value) = fallback {
        return card_text_from_base64(value);
    }
    match chara_error {
        Some(error) => Err(error),
        None => Err(CardError::NoCardChunk),
    }
}

/// Split `bytes` into its first `n` bytes and the remainder, or `None` when fewer
/// than `n` bytes remain.
fn split_first(bytes: &[u8], n: usize) -> Option<(&[u8], &[u8])> {
    (bytes.len() >= n).then(|| bytes.split_at(n))
}

/// A `tEXt` chunk's data is the keyword, one NUL, then the text.
fn text_chunk_fields(data: &[u8]) -> Option<(&[u8], &[u8])> {
    let split = data.iter().position(|&byte| byte == 0)?;
    Some((&data[..split], &data[split + 1..]))
}

/// Decode a card chunk's base64 text. Padded is the norm; a card written without
/// padding still has to load, so the unpadded engine is the fallback.
fn card_text_from_base64(encoded: &[u8]) -> Result<String, CardError> {
    let decoded = STANDARD
        .decode(encoded)
        .or_else(|_| STANDARD_NO_PAD.decode(encoded))
        .map_err(|_| CardError::Base64)?;
    String::from_utf8(decoded).map_err(|_| CardError::Utf8)
}

/// Read one card file: a Markdown persona by extension, otherwise a PNG unwrapped
/// first and a JSON card read as text.
///
/// The extension decides before the bytes are sniffed, so a `.md` body is Markdown
/// text even when it happens to parse as card JSON.
///
/// # Errors
/// [`CardError::Io`] when the file cannot be read, [`CardError::EmptyMarkdown`] for a
/// persona-less `.md`, plus whatever [`card_json_from_png`] or [`parse_card_json`]
/// reports about a card's contents.
pub fn load_character(path: &Path) -> Result<Character, CardError> {
    let bytes = crate::file::read_regular(path, MAX_CARD_BYTES)?;
    if is_markdown(path) {
        return Character::from_markdown(
            &String::from_utf8(bytes).map_err(|_| CardError::Utf8)?,
            path.to_path_buf(),
        );
    }
    // The picture is settled in the same branch as the text, because a `.json` card's
    // text consumes the bytes read from disk while a `.png` card's picture is those
    // very bytes — kept, not copied a second time.
    let is_png = bytes.starts_with(PNG_SIGNATURE);
    let (text, art) = if is_png {
        (card_json_from_png(&bytes)?, Some(bytes))
    } else {
        (String::from_utf8(bytes).map_err(|_| CardError::Utf8)?, None)
    };
    let mut fields = parse_card_json(&text)?;
    if is_png {
        // The file's own pixels win over an `art` field, which would be the same
        // character at whatever size whoever packed the card happened to choose.
        fields.art = art;
    }
    Ok(Character::assembled(fields, path.to_path_buf()))
}

/// What one pass over a card directory turned up: the cards that loaded, and what
/// could not be read. A picker that simply comes up short is otherwise silent about
/// the card it could not parse.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CardScan {
    /// The cards that loaded, sorted by name.
    pub characters: Vec<Character>,
    /// The user's own card, from the same directory: the highest-ranked of `Me.png`,
    /// `Me.json` and `Me.md` by [`card_rank`]. It is never in `characters`, so nothing
    /// downstream can offer it as a character to talk to.
    pub self_card: Option<Character>,
    /// Names of files that looked like cards but could not be read or parsed.
    pub skipped: Vec<String>,
    /// Set when the directory itself could not be listed at all.
    pub listing_failed: bool,
}

/// The file stem naming the user's own card, matched whatever case it was written in.
const SELF_CARD_STEM: &str = "me";

/// List the cards in `dir`: one level deep, `.json`, `.png` and `.md` only, one file per
/// stem winning on [`card_rank`]'s extension priority, unparseable files named in
/// `skipped`, and the survivors sorted by name. A `Me.*` card loads into `self_card`
/// instead of joining the list.
///
/// A directory that cannot be listed is reported rather than silently empty, and a
/// card that cannot be parsed never fails the whole scan.
#[must_use]
pub fn scan_characters(dir: &Path) -> CardScan {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return CardScan {
            characters: Vec::new(),
            self_card: None,
            skipped: Vec::new(),
            listing_failed: true,
        };
    };
    let mut scan = CardScan::default();
    // One candidate per stem, chosen before a byte of any card is read: the loser of a
    // stem is not a card that failed, it is the same card in a worse container, so it is
    // not even reported. Keyed case-folded, because `Me.png` and `ME.png` are one card
    // however the filing system spells them, and the map's order keeps `skipped` stable.
    let mut candidates: BTreeMap<String, PathBuf> = BTreeMap::new();
    for path in entries
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path())
    {
        if !has_card_extension(&path) {
            continue;
        }
        let stem = file_stem(&path).to_ascii_lowercase();
        match candidates.get(&stem) {
            Some(kept) => {
                // Extension priority wins first. When two containers have the same
                // rank, directory enumeration order must not decide the survivor:
                // the lexicographically smaller path is the stable identity choice.
                let replace = card_rank(&path) < card_rank(kept)
                    || (card_rank(&path) == card_rank(kept) && path.as_path() < kept.as_path());
                if replace {
                    candidates.insert(stem, path);
                }
            }
            None => {
                candidates.insert(stem, path);
            }
        }
    }
    for path in candidates.into_values() {
        match load_character(&path) {
            Ok(character) if is_self_card(&path) => scan.self_card = Some(character),
            Ok(character) => scan.characters.push(character),
            Err(_) => scan.skipped.push(file_stem(&path)),
        }
    }
    scan.characters
        .sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.path.cmp(&b.path)));
    scan
}

/// A path's extension as text, or `None` when the file has none.
fn extension_of(path: &Path) -> Option<&str> {
    path.extension().and_then(|extension| extension.to_str())
}

/// Whether a file is a Markdown persona rather than a TavernCard.
#[must_use]
fn is_markdown(path: &Path) -> bool {
    extension_of(path).is_some_and(|extension| extension.eq_ignore_ascii_case("md"))
}

/// Whether a file name's extension marks a card, ignoring the case it was written in.
#[must_use]
fn has_card_extension(path: &Path) -> bool {
    extension_of(path).is_some_and(|extension| {
        matches!(
            extension.to_ascii_lowercase().as_str(),
            "json" | "png" | "md"
        )
    })
}

/// The container that wins when one stem holds several cards: `.png` first because it
/// is the one carrying the picture, then the `.json` a TavernCard export writes beside
/// it, then the hand-written Markdown persona.
#[must_use]
fn card_rank(path: &Path) -> u8 {
    match extension_of(path) {
        Some(extension) if extension.eq_ignore_ascii_case("png") => 0,
        Some(extension) if extension.eq_ignore_ascii_case("json") => 1,
        _ => 2,
    }
}

/// Whether a card file names the user rather than a character.
#[must_use]
fn is_self_card(path: &Path) -> bool {
    file_stem(path).eq_ignore_ascii_case(SELF_CARD_STEM)
}

/// The file stem a nameless card falls back to, as lossy text.
#[must_use]
fn file_stem(path: &Path) -> String {
    path.file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// The scenario entries a card offers: the `scenario` field's own entries first, then
/// every `Scenario:` clause the description carries, deduplicated in that order.
///
/// A `scenario` field is one scenario as the standard defines it, so its newlines are
/// part of that scenario; a card that offers several writes them separated by `<BR>`,
/// which is the one markup this module splits on. The standard's multi-line fields are
/// written with `\n`, and a paragraph break is not a second scenario.
#[must_use]
pub fn extract_scenarios(scenario_field: &str, description: &str) -> Vec<String> {
    let mut entries: Vec<String> = Vec::new();
    for entry in br_separated(scenario_field)
        .into_iter()
        .chain(scenarios_in_description(description))
    {
        if !entries.contains(&entry) {
            entries.push(entry);
        }
    }
    entries
}

/// The trimmed, non-empty parts `text` is split into at each `<BR>`, whatever its case,
/// with every other newline left inside its part.
#[must_use]
fn br_separated(text: &str) -> Vec<String> {
    let bytes = text.as_bytes();
    let mut parts = Vec::new();
    let mut start = 0usize;
    while let Some(mark) = find_ignore_case(bytes, BREAK_MARK, start) {
        push_scenario(&mut parts, &text[start..mark]);
        start = mark + BREAK_MARK.len();
    }
    push_scenario(&mut parts, &text[start..]);
    parts
}

fn push_scenario(parts: &mut Vec<String>, part: &str) {
    let trimmed = part.trim();
    if !trimmed.is_empty() {
        parts.push(trimmed.to_string());
    }
}

/// The text after each `Scenario:` marker in `description`, up to the first `;`,
/// `]`, or line ending — whichever closes the clause first.
#[must_use]
fn scenarios_in_description(description: &str) -> Vec<String> {
    let bytes = description.as_bytes();
    let mut entries = Vec::new();
    let mut from = 0usize;
    while let Some(mark) = find_ignore_case(bytes, SCENARIO_MARK, from) {
        let start = mark + SCENARIO_MARK.len();
        let end = description[start..]
            .find([';', ']', '\r', '\n'])
            .map_or(description.len(), |offset| start + offset);
        entries.extend(br_separated(&description[start..end]));
        from = end.max(start);
    }
    entries
}

/// Byte index of the next case-insensitive occurrence of the ASCII `needle` at or
/// after `from`. Case is folded on bytes only, so the indices stay valid UTF-8
/// boundaries in the text they came from.
fn find_ignore_case(haystack: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    haystack[from..]
        .windows(needle.len())
        .position(|window| window.eq_ignore_ascii_case(needle))
        .map(|offset| from + offset)
}

/// Replace the card's name macros in `text`: `{{char}}` with `char_name` and `{{user}}`
/// with `user_name`, whatever their case. Any other `{{...}}` spelling is left exactly
/// as written, so a card's own template vocabulary survives.
#[must_use]
pub fn expand_macros(text: &str, char_name: &str, user_name: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(open) = rest.find("{{") {
        out.push_str(&rest[..open]);
        let after = &rest[open + 2..];
        let Some(close) = after.find("}}") else {
            out.push_str(&rest[open..]);
            return out;
        };
        let macro_name = &after[..close];
        if macro_name.eq_ignore_ascii_case("char") {
            out.push_str(char_name);
        } else if macro_name.eq_ignore_ascii_case("user") {
            out.push_str(user_name);
        } else {
            out.push_str(&rest[open..open + 2 + close + 2]);
        }
        rest = &after[close + 2..];
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    /// A V2 card in the shape the spec describes, with the flat fields hidden inside
    /// `data` as the envelope puts them.
    const V2_CARD: &str = r#"{
        "spec": "chara_card_v2",
        "spec_version": "2.0",
        "data": {
            "name": "Aurelia",
            "description": "A dryad of the Eldoria glade.",
            "personality": "warm, watchful",
            "scenario": "A storm breaks over the glade.<BR>Something is wrong with the heart-tree.",
            "first_mes": "Easy there.",
            "alternate_greetings": [
                "The glade has been expecting you.",
                "Easy there."
            ],
            "system_notes": "Never break character.",
            "extensions": {}
        }
    }"#;

    /// The same card as a legacy V1 file: no `spec`, no `data`.
    const V1_CARD: &str = r#"{
        "name": "Aurelia",
        "description": "A dryad of the Eldoria glade.",
        "personality": "warm, watchful",
        "scenario": "A storm breaks over the glade.",
        "system_notes": "Never break character."
    }"#;

    /// Assemble the chunk framing for one PNG chunk, with the CRC zeroed because the
    /// reader never checks it.
    fn png_chunk(chunk_type: &[u8; 4], data: &[u8]) -> Vec<u8> {
        let length = u32::try_from(data.len()).expect("a test chunk fits a u32 length");
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&length.to_be_bytes());
        bytes.extend_from_slice(chunk_type);
        bytes.extend_from_slice(data);
        bytes.extend_from_slice(&[0, 0, 0, 0]);
        bytes
    }

    fn text_chunk(keyword: &[u8], value: &[u8]) -> Vec<u8> {
        let mut data = keyword.to_vec();
        data.push(0);
        data.extend_from_slice(value);
        png_chunk(b"tEXt", &data)
    }

    /// A minimal valid-enough PNG: signature, the card chunk holding `value` as
    /// written, a decoy chunk, IEND.
    fn png_with_value(keyword: &[u8], value: &[u8]) -> Vec<u8> {
        let mut bytes = PNG_SIGNATURE.to_vec();
        bytes.extend_from_slice(&text_chunk(keyword, value));
        bytes.extend_from_slice(&text_chunk(b"Software", b"d-persona"));
        bytes.extend_from_slice(&png_chunk(b"IEND", &[]));
        bytes
    }

    /// The same PNG with the card JSON encoded the way a real encoder writes it.
    fn png_with_card(keyword: &[u8], json: &str) -> Vec<u8> {
        png_with_value(keyword, STANDARD.encode(json).as_bytes())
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

    #[test]
    fn a_v2_card_reads_its_fields_from_the_data_envelope() {
        let fields = parse_card_json(V2_CARD).expect("the card is valid JSON");

        assert_eq!(fields.name, "Aurelia");
        assert_eq!(fields.description, "A dryad of the Eldoria glade.");
        assert_eq!(fields.personality, "warm, watchful");
        assert_eq!(
            fields.scenario,
            "A storm breaks over the glade.<BR>Something is wrong with the heart-tree."
        );
        assert_eq!(fields.system_notes, "Never break character.");
        assert_eq!(fields.first_mes, "Easy there.");
        assert_eq!(
            fields.greetings,
            vec!["The glade has been expecting you.".to_string()],
            "the greeting that repeats the opening is not an alternative to it"
        );
    }

    #[test]
    fn a_flat_v1_card_reads_the_same_fields_from_the_top_level() {
        let fields = parse_card_json(V1_CARD).expect("the card is valid JSON");

        assert_eq!(fields.name, "Aurelia");
        assert_eq!(fields.description, "A dryad of the Eldoria glade.");
        assert_eq!(fields.personality, "warm, watchful");
        assert_eq!(fields.scenario, "A storm breaks over the glade.");
        assert_eq!(fields.system_notes, "Never break character.");
    }

    #[test]
    fn a_v2_card_reads_its_post_history_instructions_from_the_data_envelope() {
        let fields = parse_card_json(
            r#"{"spec":"chara_card_v2","data":{"name":"Aurelia","post_history_instructions":"Keep each reply to two paragraphs at most."}}"#,
        )
        .expect("a card carrying the field under `data` is a card");

        assert_eq!(
            fields.post_history,
            "Keep each reply to two paragraphs at most."
        );
    }

    #[test]
    fn a_flat_v1_card_reads_its_post_history_instructions_from_the_top_level() {
        let fields = parse_card_json(
            r#"{"name":"Aurelia","post_history_instructions":"Dialogue over narration."}"#,
        )
        .expect("a flat card is still a card");

        assert_eq!(fields.post_history, "Dialogue over narration.");
    }

    #[test]
    fn post_history_missing_null_or_empty_reads_empty() {
        let missing = parse_card_json(r#"{"name":"Solo"}"#).expect("a sparse card is a card");
        assert_eq!(
            missing.post_history, "",
            "a card that writes no field has no reply instructions"
        );

        let null = parse_card_json(r#"{"name":"Solo","post_history_instructions":null}"#)
            .expect("a null field is a field the card did not write");
        assert_eq!(null.post_history, "");

        let empty = parse_card_json(r#"{"name":"Solo","post_history_instructions":""}"#)
            .expect("a card writing the shipped cards' empty value is still a card");
        assert_eq!(
            empty.post_history, "",
            "the empty string the shipped cards write is no instructions at all"
        );
    }

    #[test]
    fn a_json_writing_only_post_history_instructions_is_still_a_card() {
        let fields = parse_card_json(r#"{"post_history_instructions":"Keep each reply short."}"#)
            .expect("the field alone marks the object as a card");

        assert_eq!(fields.post_history, "Keep each reply short.");
        assert_eq!(
            fields.name, "",
            "the object is a card even though the name still falls back to the file stem"
        );
    }

    #[test]
    fn a_v2_system_prompt_answers_when_no_system_notes_is_written() {
        let fields = parse_card_json(
            r#"{"spec":"chara_card_v2","data":{"name":"Solo","system_prompt":"Stay in scene."}}"#,
        )
        .expect("a card with only the V2 name is a card");

        assert_eq!(fields.system_notes, "Stay in scene.");
    }

    #[test]
    fn system_notes_answers_when_a_card_writes_no_system_prompt() {
        let fields = parse_card_json(V1_CARD).expect("a pre-V2 card is still a card");

        assert_eq!(
            fields.system_notes, "Never break character.",
            "the older name keeps working for the cards written under it"
        );
    }

    #[test]
    fn the_v2_system_prompt_wins_when_a_card_writes_both_names() {
        let fields = parse_card_json(
            r#"{"system_prompt":"The newer text.","system_notes":"The older text."}"#,
        )
        .expect("a card writing both names is a card");

        assert_eq!(fields.system_notes, "The newer text.");
    }

    #[test]
    fn instructions_blank_under_both_names_read_empty() {
        let fields = parse_card_json(r#"{"system_prompt":"   ","system_notes":"   "}"#)
            .expect("a card with nothing to say is still a card");

        assert_eq!(fields.system_notes, "");
    }

    #[test]
    fn a_blank_system_prompt_falls_back_to_the_system_notes_it_leaves_behind() {
        let fields = parse_card_json(r#"{"system_prompt":"","system_notes":"The older text."}"#)
            .expect("a card that clears the newer name is a card");

        assert_eq!(
            fields.system_notes, "The older text.",
            "a blank field counts as absent, so the older name answers"
        );
    }

    #[test]
    fn the_cards_own_opening_is_read_from_first_mes() {
        let fields =
            parse_card_json(r#"{"name":"Solo","first_mes":"Easy there."}"#).expect("a card");

        assert_eq!(fields.first_mes, "Easy there.");
    }

    #[test]
    fn alternate_greetings_are_read_in_the_order_the_card_writes_them() {
        let fields = parse_card_json(
            r#"{"first_mes":"One.","alternate_greetings":["Two.","Three.","One."]}"#,
        )
        .expect("a card with greetings is a card");

        assert_eq!(
            fields.greetings,
            vec!["Two.".to_string(), "Three.".to_string()],
            "in card order, and the opening is not also one of its own alternatives"
        );
    }

    #[test]
    fn a_blank_or_repeated_greeting_contributes_nothing_to_the_list() {
        let fields = parse_card_json(
            r#"{"alternate_greetings":["  ","First.","First.","First.","Second.",""]}"#,
        )
        .expect("a card with greetings is a card");

        assert_eq!(
            fields.greetings,
            vec!["First.".to_string(), "Second.".to_string()],
            "duplicates collapse on the untrimmed text a card repeats"
        );
    }

    #[test]
    fn a_greeting_that_is_not_a_string_contributes_nothing() {
        let fields = parse_card_json(
            r#"{"first_mes":"One.","alternate_greetings":["Two.",42,null,["nested"],"Three."]}"#,
        )
        .expect("a card with a malformed greeting is still a card");

        assert_eq!(
            fields.greetings,
            vec!["Two.".to_string(), "Three.".to_string()]
        );
    }

    #[test]
    fn a_missing_or_non_array_greeting_field_yields_no_greetings() {
        let fields = parse_card_json(r#"{"name":"Solo","alternate_greetings":"not a list"}"#)
            .expect("a card with a field of the wrong shape is still a card");

        assert!(fields.greetings.is_empty());
    }

    /// A card assembled from parsed fields, so `openings()` can be read off the
    /// `Character` the picker actually holds rather than off the raw fields.
    fn assembled_from(json: &str) -> Character {
        let fields = parse_card_json(json).expect("a card is a card");
        Character::assembled(fields, PathBuf::from("card.json"))
    }

    #[test]
    fn the_cards_own_opening_leads_its_alternates_in_the_offered_order() {
        let card =
            assembled_from(r#"{"first_mes":"One.","alternate_greetings":["Two.","Three."]}"#);

        assert_eq!(
            card.openings(),
            vec!["One.", "Two.", "Three."],
            "the card's own opening is a row of its own, ahead of the alternates",
        );
    }

    #[test]
    fn a_card_writing_no_first_mes_offers_only_its_alternates() {
        let blank = assembled_from(r#"{"first_mes":"   ","alternate_greetings":["Only one."]}"#);

        assert_eq!(
            blank.openings(),
            vec!["Only one."],
            "a blank opening contributes no row, so the list is the alternates alone",
        );

        let unwritten = assembled_from(r#"{"alternate_greetings":["Only one."]}"#);
        assert_eq!(unwritten.openings(), vec!["Only one."]);
    }

    #[test]
    fn a_card_with_neither_opening_nor_alternate_offers_nothing() {
        assert!(assembled_from(r#"{"name":"Solo"}"#).openings().is_empty());
    }

    #[test]
    fn a_markdown_persona_offers_no_opening_rows() {
        let character =
            Character::from_markdown(MARKDOWN_CARD, PathBuf::from("socratic-reviewer.md"))
                .expect("a body with text is a character");

        assert!(
            character.openings().is_empty(),
            "a Markdown persona has no opening message to offer, so it offers no rows",
        );
    }

    #[test]
    fn a_missing_or_null_field_reads_as_empty() {
        let fields = parse_card_json(r#"{"name":"Solo","personality":null}"#)
            .expect("a sparse card is still a card");

        assert_eq!(fields.name, "Solo");
        assert_eq!(fields.personality, "");
        assert_eq!(fields.description, "");
    }

    #[test]
    fn a_json_object_that_is_not_a_card_is_refused() {
        assert!(matches!(parse_card_json("{}"), Err(CardError::NotACard)));
        assert!(matches!(
            parse_card_json(r#"{"version":1,"files":[]}"#),
            Err(CardError::NotACard)
        ));
        assert!(matches!(parse_card_json("[]"), Err(CardError::NotACard)));
    }

    #[test]
    fn malformed_card_json_is_an_error() {
        assert!(matches!(
            parse_card_json("{not json"),
            Err(CardError::Json(_))
        ));
    }

    #[test]
    fn a_hand_built_png_round_trips_its_card_json() {
        let bytes = png_with_card(b"chara", V2_CARD);

        let recovered = card_json_from_png(&bytes).expect("the chunk carries the card");
        assert_eq!(recovered, V2_CARD);
        let fields = parse_card_json(&recovered).expect("the recovered JSON parses");
        assert_eq!(fields.name, "Aurelia");
        assert_eq!(
            fields.greetings,
            vec!["The glade has been expecting you.".to_string()],
            "the greetings survive the chunk the same way the rest of the card does"
        );
    }

    #[test]
    fn a_ccv3_chunk_answers_when_no_chara_chunk_is_written() {
        let bytes = png_with_card(b"ccv3", V1_CARD);

        let recovered = card_json_from_png(&bytes).expect("the fallback keyword is accepted");
        assert_eq!(recovered, V1_CARD);
    }

    #[test]
    fn a_corrupt_chara_chunk_falls_back_to_a_readable_ccv3() {
        let mut bytes = PNG_SIGNATURE.to_vec();
        bytes.extend_from_slice(&text_chunk(b"chara", b"not base64 at !!!"));
        bytes.extend_from_slice(&text_chunk(b"ccv3", STANDARD.encode(V1_CARD).as_bytes()));
        bytes.extend_from_slice(&png_chunk(b"IEND", &[]));

        assert_eq!(
            card_json_from_png(&bytes).expect("the readable fallback answers"),
            V1_CARD
        );
    }

    #[test]
    fn a_corrupt_chara_chunk_with_no_fallback_reports_why() {
        let mut bytes = PNG_SIGNATURE.to_vec();
        bytes.extend_from_slice(&text_chunk(b"chara", b"not base64 at !!!"));
        bytes.extend_from_slice(&png_chunk(b"IEND", &[]));

        assert!(matches!(card_json_from_png(&bytes), Err(CardError::Base64)));
    }

    #[test]
    fn a_non_png_and_a_cardless_png_are_errors_not_panics() {
        assert!(matches!(
            card_json_from_png(b"GIF89a"),
            Err(CardError::NotPng)
        ));

        let mut bytes = PNG_SIGNATURE.to_vec();
        bytes.extend_from_slice(&png_chunk(b"tEXt", b"Software\0d-persona"));
        assert!(matches!(
            card_json_from_png(&bytes),
            Err(CardError::NoCardChunk)
        ));
    }

    #[test]
    fn a_chunk_length_past_the_end_of_the_file_stops_the_walk() {
        let mut bytes = PNG_SIGNATURE.to_vec();
        bytes.extend_from_slice(&4096u32.to_be_bytes());
        bytes.extend_from_slice(b"tEXt");
        bytes.extend_from_slice(b"chara\0short");

        assert!(matches!(
            card_json_from_png(&bytes),
            Err(CardError::NoCardChunk)
        ));
    }

    #[test]
    fn a_card_chunk_behind_a_large_chunk_is_still_found() {
        let filler = text_chunk(b"Comment", &[b'x'; 500]);
        let mut bytes = PNG_SIGNATURE.to_vec();
        bytes.extend_from_slice(&filler);
        bytes.extend_from_slice(&text_chunk(b"chara", STANDARD.encode(V2_CARD).as_bytes()));
        bytes.extend_from_slice(&png_chunk(b"IEND", &[]));

        assert_eq!(
            card_json_from_png(&bytes).expect("the walk steps by chunk length"),
            V2_CARD
        );
    }

    #[test]
    fn the_chara_chunk_wins_when_a_card_carries_both_keywords() {
        let mut bytes = PNG_SIGNATURE.to_vec();
        bytes.extend_from_slice(&text_chunk(b"ccv3", STANDARD.encode(V1_CARD).as_bytes()));
        bytes.extend_from_slice(&text_chunk(b"chara", STANDARD.encode(V2_CARD).as_bytes()));
        bytes.extend_from_slice(&png_chunk(b"IEND", &[]));

        assert_eq!(
            card_json_from_png(&bytes).expect("chara is preferred"),
            V2_CARD
        );
    }

    #[test]
    fn an_unpadded_card_chunk_still_decodes() {
        let encoded = STANDARD_NO_PAD.encode(V1_CARD);
        let bytes = png_with_value(b"chara", encoded.as_bytes());

        assert_eq!(
            card_json_from_png(&bytes).expect("no padding is tolerated"),
            V1_CARD
        );
    }

    /// A hand-written persona in the shape the `characters/` directory ships.
    const MARKDOWN_CARD: &str = "# Socratic reviewer\n\nAsk one question at a time.\n";

    #[test]
    fn a_markdown_card_takes_its_name_from_the_file_stem() {
        let character =
            Character::from_markdown(MARKDOWN_CARD, PathBuf::from("socratic-reviewer.md"))
                .expect("a body with text is a character");

        assert_eq!(character.name, "socratic-reviewer");
        assert_eq!(character.path, PathBuf::from("socratic-reviewer.md"));
        assert_eq!(character.description, MARKDOWN_CARD.trim());
        assert!(
            character.scenarios.is_empty(),
            "a Markdown persona offers no scenario to choose between"
        );
        assert!(character.personality.is_empty());
        assert!(character.system_notes.is_empty());
        assert!(
            character.first_mes.is_empty() && character.greetings.is_empty(),
            "a Markdown persona has no opening message to offer"
        );
    }

    #[test]
    fn a_markdown_card_sends_its_markdown_to_the_model_unlabelled() {
        let body = "Rules:\n- **never** patch the code\n  - `sub-item`\n\n";

        let character = Character::from_markdown(body, PathBuf::from("reviewer.md"))
            .expect("a body is a persona");

        assert_eq!(
            character.system_prompt(None),
            "You are reviewer.\nRules:\n- **never** patch the code\n  - `sub-item`",
            "trimmed at the ends, otherwise exactly as written"
        );
    }

    #[test]
    fn a_markdown_persona_carries_no_post_history() {
        let character = Character::from_markdown(MARKDOWN_CARD, PathBuf::from("socratic.md"))
            .expect("a body is a persona");

        assert_eq!(
            character.post_history, "",
            "the standard gives a Markdown persona no field apart from its body",
        );
    }

    #[test]
    fn a_blank_markdown_card_fails_the_way_an_unparseable_card_does() {
        assert!(matches!(
            Character::from_markdown("  \n\t\n", PathBuf::from("empty.md")),
            Err(CardError::EmptyMarkdown)
        ));
    }

    #[test]
    fn scan_lists_markdown_personas_with_the_cards() {
        let scratch = Scratch::new("markdown");
        scratch.write("socratic-reviewer.md", MARKDOWN_CARD);
        scratch.write("UPPER.MD", "# Beta\nSecond persona.");
        scratch.write("empty.md", "   \n");
        scratch.write("Zeta.json", r#"{"name":"Zeta","description":"d"}"#);
        scratch.write("notes.txt", "# Not A Persona");

        let scan = scan_characters(&scratch.0);
        let names: Vec<&str> = scan
            .characters
            .iter()
            .map(|card| card.name.as_str())
            .collect();

        assert_eq!(names, vec!["UPPER", "Zeta", "socratic-reviewer"]);
        assert_eq!(
            scan.characters[0].description, "# Beta\nSecond persona.",
            "a heading never becomes the name: the file stem does"
        );
        assert_eq!(
            scan.skipped,
            vec!["empty".to_string()],
            "the persona with no body is named, not listed"
        );
    }

    #[test]
    fn a_scenario_clause_inside_the_description_is_harvested() {
        let description = "[Genre: fantasy; Tags: adventure, Magic; Scenario: You were attacked by beasts while wandering the magical forest of Eldoria. Aurelia found you and brought you to her glade where you are recovering.]";

        assert_eq!(
            extract_scenarios("", description),
            vec![
                "You were attacked by beasts while wandering the magical forest of Eldoria. Aurelia found you and brought you to her glade where you are recovering."
                    .to_string()
            ]
        );
    }

    #[test]
    fn br_markup_splits_a_scenario_field_and_duplicates_collapse() {
        let field = "First one.<BR>Second one.<br>First one.\n\n";

        assert_eq!(
            extract_scenarios(field, ""),
            vec!["First one.".to_string(), "Second one.".to_string()]
        );
    }

    #[test]
    fn a_multi_line_scenario_field_is_one_scenario() {
        let field = "A storm breaks over the glade.\nSomething is wrong with the heart-tree.";

        assert_eq!(
            extract_scenarios(field, ""),
            vec![field.to_string()],
            "the standard's `\\n` keeps one scenario whole; only <BR> separates several"
        );
    }

    #[test]
    fn a_scenario_repeated_by_the_description_is_listed_once() {
        let description = "[Scenario: The glade is dying.]";

        assert_eq!(
            extract_scenarios("The glade is dying.", description),
            vec!["The glade is dying.".to_string()]
        );
    }

    #[test]
    fn the_scenario_marker_is_found_whatever_its_case() {
        let description = "Intro text. [SCENARIO: A caravan arrives.]";

        assert_eq!(
            extract_scenarios("", description),
            vec!["A caravan arrives.".to_string()]
        );
    }

    #[test]
    fn the_name_macros_expand_whatever_their_case_and_leave_others_alone() {
        assert_eq!(
            expand_macros("{{char}} meets {{user}}.", "Aria", "Efren"),
            "Aria meets Efren."
        );
        assert_eq!(
            expand_macros("{{CHAR}} and {{User}}", "Aria", "Efren"),
            "Aria and Efren",
            "the macro names are read whatever their case"
        );
        assert_eq!(
            expand_macros("{{description}} stays {{char}}", "Aria", "Efren"),
            "{{description}} stays Aria",
            "a macro this module does not know is left as written"
        );
        assert_eq!(
            expand_macros("no macros here", "Aria", "Efren"),
            "no macros here"
        );
        assert_eq!(expand_macros("{{char", "Aria", "Efren"), "{{char");
        assert_eq!(
            expand_macros("漢{{user}}字", "Aria", "Efren"),
            "漢Efren字",
            "multibyte text around a macro survives"
        );
    }

    #[test]
    fn a_seraphina_shaped_png_yields_the_scenario_hidden_in_its_description() {
        let json = r#"{"spec":"chara_card_v2","spec_version":"2.0","data":{"name":"Aurelia","description":"A dryad of the Eldoria glade.\n[Genre: fantasy; Tags: adventure, Magic; Scenario: You were attacked by beasts while wandering the magical forest of Eldoria. Aurelia found you and brought you to her glade where you are recovering.]","personality":"warm","scenario":"","first_mes":"Easy there.","system_notes":""}}"#;
        let bytes = png_with_card(b"ccv3", json);

        let fields = parse_card_json(&card_json_from_png(&bytes).expect("the card is embedded"))
            .expect("the recovered JSON parses");

        assert_eq!(fields.scenario, "");
        assert_eq!(
            extract_scenarios(&fields.scenario, &fields.description),
            vec![
                "You were attacked by beasts while wandering the magical forest of Eldoria. Aurelia found you and brought you to her glade where you are recovering."
                    .to_string()
            ]
        );
    }

    #[test]
    fn the_prompt_omits_blank_sections_and_appends_the_chosen_scenario() {
        let sparse = Character {
            name: "Aurelia".to_string(),
            path: PathBuf::from("Aurelia.png"),
            scenarios: vec!["In the glade.".to_string()],
            description: "A dryad of the Eldoria glade.".to_string(),
            personality: String::new(),
            system_notes: String::new(),
            post_history: String::new(),
            first_mes: String::new(),
            greetings: Vec::new(),
            art: None,
        };
        assert_eq!(
            sparse.system_prompt(None),
            "You are Aurelia.\nA dryad of the Eldoria glade."
        );
        assert_eq!(
            sparse.system_prompt(Some("In the glade.")),
            "You are Aurelia.\nA dryad of the Eldoria glade.\nScenario: In the glade."
        );
        assert_eq!(
            sparse.system_prompt(Some("   ")),
            sparse.system_prompt(None),
            "a blank scenario adds no line"
        );

        let full = Character {
            personality: "warm, watchful".to_string(),
            system_notes: "Never break character.".to_string(),
            ..sparse.clone()
        };
        assert_eq!(
            full.system_prompt(None),
            "You are Aurelia.\nA dryad of the Eldoria glade.\nPersonality: warm, watchful\nNever break character."
        );

        let bare = Character {
            description: String::new(),
            ..sparse
        };
        assert_eq!(bare.system_prompt(None), "You are Aurelia.");
    }

    #[test]
    fn scan_skips_unparseable_cards_and_names_an_empty_card_by_its_file() {
        let scratch = Scratch::new("scan");
        scratch.write("Zeta.json", r#"{"name":"Zeta","description":"d"}"#);
        scratch.write("broken.json", "{not json");
        scratch.write("alpha.json", r#"{"name":"","description":"unnamed"}"#);
        scratch.write("notes.txt", r#"{"name":"Not A Card"}"#);
        scratch.write("upper.JSON", r#"{"name":"Beta"}"#);

        let scan = scan_characters(&scratch.0);
        let names: Vec<&str> = scan
            .characters
            .iter()
            .map(|card| card.name.as_str())
            .collect();

        assert_eq!(names, vec!["Beta", "Zeta", "alpha"]);
        assert_eq!(scan.characters[2].path, scratch.0.join("alpha.json"));
        assert_eq!(
            scan.skipped,
            vec!["broken".to_string()],
            "the card that failed to parse is named, not dropped in silence"
        );
    }

    #[test]
    fn scan_skips_a_json_that_is_not_a_card_and_names_it() {
        let scratch = Scratch::new("not-a-card");
        scratch.write("Zeta.json", r#"{"name":"Zeta","description":"d"}"#);
        scratch.write("config.json", r#"{"version":1}"#);

        let scan = scan_characters(&scratch.0);

        assert_eq!(scan.characters.len(), 1);
        assert_eq!(
            scan.skipped,
            vec!["config".to_string()],
            "a stray JSON file is named as skipped instead of listed as a character"
        );
    }

    #[test]
    fn scan_sorts_two_cards_of_the_same_name_by_path() {
        let scratch = Scratch::new("tie");
        scratch.write("a.json", r#"{"name":"Same"}"#);
        scratch.write("b.json", r#"{"name":"Same"}"#);

        let scan = scan_characters(&scratch.0);

        assert_eq!(scan.characters.len(), 2);
        assert_eq!(scan.characters[0].path, scratch.0.join("a.json"));
        assert_eq!(scan.characters[1].path, scratch.0.join("b.json"));
        assert!(scan.skipped.is_empty());
        assert!(!scan.listing_failed);
    }

    #[test]
    fn equal_rank_case_folded_stems_have_a_path_tie_break() {
        let scratch = Scratch::new("path-tie");
        // Write the lexicographically larger path first: the result must not depend
        // on enumeration or creation order when both candidates have the same rank.
        scratch.write("same.JSON", r#"{"name":"loser"}"#);
        scratch.write("Same.json", r#"{"name":"winner"}"#);

        let scan = scan_characters(&scratch.0);

        assert_eq!(scan.characters.len(), 1);
        assert_eq!(scan.characters[0].path, scratch.0.join("Same.json"));
        assert_eq!(scan.characters[0].name, "winner");
        assert!(scan.skipped.is_empty());
    }

    #[test]
    fn the_me_card_is_not_a_character() {
        let scratch = Scratch::new("me-card");
        scratch.write("Me.json", r#"{"name":"Efren","description":"writes Rust"}"#);
        scratch.write("Aurelia.json", V2_CARD);

        let scan = scan_characters(&scratch.0);

        assert_eq!(scan.characters.len(), 1, "only Aurelia is on offer");
        assert_eq!(scan.characters[0].name, "Aurelia");
        let me = scan.self_card.expect("the Me card loads");
        assert_eq!(me.name, "Efren");
        assert_eq!(me.description, "writes Rust");
        assert!(scan.skipped.is_empty(), "a Me card is not a skipped file");
    }

    #[test]
    fn the_me_png_card_carries_its_own_picture() {
        let scratch = Scratch::new("me-art");
        std::fs::write(scratch.0.join("Me.png"), png_with_card(b"chara", V2_CARD))
            .expect("the picture card is written");

        let scan = scan_characters(&scratch.0);

        assert!(
            scan.self_card
                .expect("a Me.png loads through the same door as any card")
                .art
                .is_some(),
            "the file's own pixels ride along"
        );
        assert!(
            scan.characters.is_empty(),
            "and none of it reaches the character list"
        );
    }

    #[test]
    fn two_cards_of_one_stem_collapse_to_the_png() {
        let scratch = Scratch::new("dupe");
        scratch.write(
            "Aurelia.json",
            r#"{"name":"Aurelia","description":"from the json"}"#,
        );
        std::fs::write(
            scratch.0.join("Aurelia.png"),
            png_with_card(b"chara", V2_CARD),
        )
        .expect("the picture twin is written");

        let scan = scan_characters(&scratch.0);

        assert_eq!(
            scan.characters.len(),
            1,
            "one card, not an export pair twice"
        );
        assert_eq!(scan.characters[0].path, scratch.0.join("Aurelia.png"));
        assert!(
            scan.characters[0].art.is_some(),
            "the .png wins because it is the container carrying the picture"
        );
        assert!(
            scan.skipped.is_empty(),
            "the loser of a stem is the same card, so it is not reported"
        );
    }

    #[test]
    fn a_broken_png_wins_over_its_json_twin_and_is_reported() {
        let scratch = Scratch::new("broken-png");
        scratch.write("Beta.json", r#"{"name":"Beta","description":"readable"}"#);
        std::fs::write(scratch.0.join("Beta.png"), "not a png").expect("the bad card is written");

        let scan = scan_characters(&scratch.0);

        assert!(
            scan.characters.is_empty(),
            "the readable twin is not quietly substituted for the broken winner"
        );
        assert_eq!(scan.skipped, vec!["Beta".to_string()]);
    }

    #[test]
    fn one_me_card_survives_its_own_export_pair() {
        let scratch = Scratch::new("me-dupe");
        scratch.write(
            "Me.json",
            r#"{"name":"Efren","description":"from the json"}"#,
        );
        std::fs::write(scratch.0.join("Me.png"), png_with_card(b"chara", V2_CARD))
            .expect("the picture twin is written");

        let scan = scan_characters(&scratch.0);

        let me = scan.self_card.expect("one Me card, the highest-ranked");
        assert!(
            me.art.is_some(),
            "the Me.png outranks the Me.json written beside it"
        );
        assert_eq!(scan.characters, Vec::new());
    }

    #[test]
    fn a_missing_directory_reports_a_failed_listing() {
        let missing = std::env::temp_dir().join("d-persona-no-such-dir");

        let scan = scan_characters(&missing);
        assert!(scan.characters.is_empty());
        assert!(
            scan.listing_failed,
            "an unlistable directory is reported, not read as an empty one"
        );
    }

    #[test]
    fn a_png_card_loads_through_the_same_door_as_a_json_card() {
        let scratch = Scratch::new("load");
        let card = scratch.0.join("Aurelia.png");
        let bytes = png_with_card(b"chara", V2_CARD);
        std::fs::write(&card, &bytes).expect("the card is written");

        let loaded = load_character(&card).expect("the card loads");

        assert_eq!(loaded.name, "Aurelia");
        assert_eq!(loaded.path, card);
        assert_eq!(
            loaded.scenarios,
            vec![
                "A storm breaks over the glade.".to_string(),
                "Something is wrong with the heart-tree.".to_string()
            ]
        );
    }

    #[test]
    fn a_card_that_is_not_readable_reports_an_io_error() {
        assert!(matches!(
            load_character(Path::new("/nonexistent/d-persona-card.json")),
            Err(CardError::Io(_))
        ));
    }

    /// The card the project ships, read from the crate root the test runs in. It is
    /// held to the same rules as any third-party card, so it is loaded here rather
    /// than trusted: a migration that moved a field somewhere the reader no longer
    /// looks has to fail something.
    #[test]
    fn the_shipped_chef_card_loads_with_resolved_instructions_and_two_openings() {
        let loaded =
            load_character(Path::new("characters/Chef.json")).expect("the shipped card loads");

        assert_eq!(loaded.name, "Chef");
        assert!(
            !loaded.system_notes.trim().is_empty(),
            "the instructions live under system_prompt and must still resolve",
        );
        assert!(
            !loaded.first_mes.trim().is_empty(),
            "the card opens with its own first message",
        );
        assert_eq!(
            loaded.greetings.len(),
            2,
            "the card offers exactly two alternate openings",
        );
        assert_eq!(
            loaded.openings().len(),
            3,
            "its own opening and its two alternates are the three rows the picker lists",
        );
        assert_eq!(
            loaded.openings()[0],
            loaded.first_mes,
            "and the card's own opening is the first of them",
        );
        for greeting in &loaded.greetings {
            assert!(!greeting.trim().is_empty(), "an opening is never blank");
            assert_ne!(greeting, &loaded.first_mes, "and never the opening itself");
        }
        assert_ne!(
            loaded.greetings[0], loaded.greetings[1],
            "the two openings are different situations",
        );
        assert_eq!(
            loaded.scenarios.len(),
            3,
            "the three <BR>-separated scenarios are still harvested",
        );
        assert!(
            !loaded.post_history.trim().is_empty(),
            "the card's brevity ask rides with it and must survive the load",
        );
        assert!(
            loaded.art.is_some(),
            "the picture moved under extensions and must still decode",
        );
    }

    /// Some bytes with a PNG's signature on the front, standing in for a picture: this
    /// module only lifts and decodes base64, so the payload never has to be a real image.
    const FAKE_ART: &[u8] = b"\x89PNG\r\n\x1a\nfake pixels";

    #[test]
    fn a_json_card_keeps_the_bytes_of_its_base64_art_field() {
        let scratch = Scratch::new("art");
        let card = scratch.0.join("Aurelia.json");
        let json = format!(
            r#"{{"spec":"chara_card_v2","spec_version":"2.0","data":{{"name":"Aurelia","art":"{}"}}}}"#,
            STANDARD.encode(FAKE_ART)
        );
        std::fs::write(&card, &json).expect("the card is written");

        let loaded = load_character(&card).expect("the card loads");

        assert_eq!(loaded.name, "Aurelia", "the art rides beside the text");
        assert_eq!(loaded.art.as_deref(), Some(FAKE_ART));
    }

    #[test]
    fn an_unpadded_art_field_decodes_like_a_card_chunk_does() {
        let encoded = STANDARD_NO_PAD.encode(FAKE_ART);

        let fields = parse_card_json(&format!(r#"{{"name":"Solo","art":"{encoded}"}}"#))
            .expect("a card with art is still a card");

        assert_eq!(fields.art.as_deref(), Some(FAKE_ART));
    }

    #[test]
    fn art_written_under_extensions_answers_before_a_top_level_art() {
        let json = format!(
            r#"{{"spec":"chara_card_v2","data":{{"name":"Aurelia","art":"{}","extensions":{{"art":"{}"}}}}}}"#,
            STANDARD.encode(b"the older picture"),
            STANDARD.encode(FAKE_ART),
        );

        let fields = parse_card_json(&json).expect("a card with art is still a card");

        assert_eq!(
            fields.art.as_deref(),
            Some(FAKE_ART),
            "the spec puts application keys under extensions, so that picture wins",
        );
    }

    #[test]
    fn a_top_level_art_field_decodes_when_no_extensions_art_is_written() {
        let json = format!(
            r#"{{"name":"Solo","art":"{}","extensions":{{"license":"ISC"}}}}"#,
            STANDARD.encode(FAKE_ART),
        );

        let fields = parse_card_json(&json).expect("a pre-V2 card is still a card");

        assert_eq!(
            fields.art.as_deref(),
            Some(FAKE_ART),
            "the top-level spelling is what this project's own cards shipped with",
        );
    }

    #[test]
    fn art_that_will_not_decode_under_extensions_falls_back_to_the_top_level_art() {
        let json = format!(
            r#"{{"name":"Solo","art":"{}","extensions":{{"art":"not base64 at !!!"}}}}"#,
            STANDARD.encode(FAKE_ART),
        );

        let fields = parse_card_json(&json).expect("a card with a bad picture is a card");

        assert_eq!(fields.art.as_deref(), Some(FAKE_ART));
    }

    #[test]
    fn a_card_whose_art_will_not_decode_still_loads() {
        let scratch = Scratch::new("art-broken");
        let card = scratch.0.join("Solo.json");
        std::fs::write(&card, r#"{"name":"Solo","art":"not base64 at !!!"}"#)
            .expect("the card is written");

        let loaded = load_character(&card).expect("a corrupt picture does not sink the card");

        assert_eq!(loaded.name, "Solo");
        assert_eq!(loaded.art, None, "the art that failed is simply no art");
    }

    #[test]
    fn a_field_that_is_not_a_string_is_no_art() {
        let fields = parse_card_json(r#"{"name":"Solo","art":null,"description":"d"}"#)
            .expect("a sparse card is a card");

        assert_eq!(fields.art, None);
    }

    #[test]
    fn a_png_card_carries_its_own_file_as_its_art() {
        let scratch = Scratch::new("art-png");
        let card = scratch.0.join("Aurelia.png");
        let bytes = png_with_card(b"chara", V2_CARD);
        std::fs::write(&card, &bytes).expect("the card is written");

        let loaded = load_character(&card).expect("the card loads");

        assert_eq!(
            loaded.art.as_deref(),
            Some(bytes.as_slice()),
            "the pixels the card was read from are the picture, kept once",
        );
    }

    #[test]
    fn bounded_filesystem_inputs() {
        let scratch = Scratch::new("bounded-card");
        let directory = scratch.0.join("directory.json");
        std::fs::create_dir(&directory).expect("the special-file fixture is a directory");
        let error = load_character(&directory).expect_err("a directory is not a card file");
        assert!(
            matches!(error, CardError::Io(ref error) if error.kind() == std::io::ErrorKind::InvalidInput),
            "special files are rejected before opening"
        );

        #[cfg(unix)]
        {
            let fifo = scratch.0.join("fifo.md");
            let status = std::process::Command::new("mkfifo")
                .arg(&fifo)
                .status()
                .expect("mkfifo is available for the special-file fixture");
            assert!(status.success());
            let error = load_character(&fifo).expect_err("a FIFO must not block a card read");
            assert!(
                matches!(error, CardError::Io(ref error) if error.kind() == std::io::ErrorKind::InvalidInput),
                "the FIFO is rejected from metadata without being opened"
            );
        }

        let under = scratch.0.join("under.json");
        scratch.write("under.json", V1_CARD);
        assert!(
            load_character(&under).is_ok(),
            "a regular file below the cap still loads"
        );
        #[cfg(unix)]
        {
            let link = scratch.0.join("under-link.json");
            std::os::unix::fs::symlink(&under, &link).expect("the card symlink is created");
            assert!(
                load_character(&link).is_ok(),
                "a symlink to a regular card still loads"
            );
        }

        let over = scratch.0.join("over.json");
        let file = std::fs::File::create(&over).expect("the oversize fixture is created");
        file.set_len(MAX_CARD_BYTES as u64 + 1)
            .expect("the sparse fixture exceeds the card cap");
        let error = load_character(&over).expect_err("an oversize card is rejected");
        assert!(
            matches!(error, CardError::Io(ref error) if error.kind() == std::io::ErrorKind::InvalidData),
            "the read is capped independently of metadata.len()"
        );
    }

    #[test]
    fn a_markdown_persona_carries_no_art() {
        let character = Character::from_markdown(MARKDOWN_CARD, PathBuf::from("socratic.md"))
            .expect("a body is a persona");

        assert_eq!(character.art, None, "a text-only card has nothing to paint");
    }
}
