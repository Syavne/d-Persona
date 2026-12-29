# SillyTavern Character Cards — Embedding Data in PNG Files

This document explains how to create SillyTavern-compatible `.png` character cards that embed all character data directly inside the image file.

---

## How PNG Cards Work

A SillyTavern character card is a standard PNG image with an embedded JSON block following the `chara_card_v2` specification. The JSON lives inside a text chunk named `chara` within the PNG file structure. When you import the `.png` into SillyTavern, it reads both the visible portrait and the hidden data simultaneously — one self-contained file.

Under the hood, SillyTavern uses the `png-chunks-extract` and `png-chunk-text` libraries to read PNG metadata. The `chara` keyword's text data is **base64-encoded** — not raw JSON. When writing a card, you must base64-encode the JSON before embedding it; when reading, SillyTavern decodes from base64 first.

```
PNG Header → IHDR → IDAT → [tEXt chunk: chara = {base64(JSON)}] → IEND
```

The decoded text data contains a complete JSON object matching this schema:

```json
{
  "spec": "chara_card_v2",
  "spec_version": "2.0",
  "data": {
    "name": "",
    "description": "",
    "personality": "",
    "scenario": "",
    "first_mes": "",
    "mes_example": "",
    "creator_notes": "",
    "system_prompt": "",
    "post_history_instructions": "",
    "alternate_greetings": [],
    "tags": [],
    "creator": "",
    "character_version": "",
    "extensions": {}
  }
}
```

`extensions` is the standard's slot for application keys; this project reads a base64 PNG
from `data.extensions.art` and its own card also writes `extensions.license`, so the empty
object above is only a placeholder.

Newer SillyTavern versions support `chara_card_v3` (adds asset fields), but v2 cards import everywhere and remain fully backward compatible. Some encoders write the same JSON under a `ccv3` chunk keyword; d-persona reads that as a fallback when `chara` is absent or unreadable.

This project reads one picture the v2 schema above leaves to applications: a base64-encoded PNG under `data.extensions.art`, or under the older top-level `data.art` that this project's first cards used. A `.png` card's own pixels are its picture; the field is for `.json` cards.

---

## Mapping Our .md Files to Card JSON Fields

Here is how a `.md` profile written in this shape maps onto the card fields, as guidance for building a card:

| PNG Card Field | Source in .md File | Notes |
|----------------|-------------------|-------|
| `name` | Title line (`# Name — Descriptor`) | First name only, no descriptor |
| `description` | "Character Description (for roleplay context)" paragraph | Single-paragraph summary; copy verbatim |
| `personality` | System Prompt → `YOUR PERSONALITY`, `YOUR LIKES`, `YOUR DISLIKES`, `YOUR PREFERENCES & DESIRES` sections | Combine into one block using `\n\n` between subsections. Use second person (`{{char}} is...`) throughout. |
| `scenario` | The scenario you write for the card | Defines the context for the user's first encounter with {{char}} |
| `first_mes` | The opening message you write for the card | Must be a quoted string; sets tone and establishes relationship dynamic |
| `mes_example` | "Example Dialogue" section from .md file | Format as `<START>\n{{user}}: ...\n{{char}}: ...` — use the 2–3 most representative exchanges. Join with `\n\n` |
| `system_prompt` | Full System Prompt block (without triple backticks) | Strip the outer ``` markers; preserve all internal structure and subsections |
| `post_history_instructions` | Closing "reply style" paragraph of the .md body (a card-authoring mapping; d-persona's own `.md` loader never fills this field) | The brevity ask, written as the card's last word — e.g. "Keep each reply short and in scene: two paragraphs at most, dialogue over narration, and never recap what {{user}} already knows." d-persona folds it into the end of its one system message |
| `Me.*` — the card about you | `Me.md`: its whole body is the description, and the file stem is the name | Not a character. d-persona reads `name`, `description` and the picture from it and nothing else; the description goes to the model as an `About the user` block, the name becomes what `{{user}}` expands to, and the card is never offered on the F3 screen |
| `tags` | Derived from character archetype | e.g., `"original"`, `"slice-of-life"` |
| `creator` | Project name or author | Use `"Assistant"` as the project identifier |
| `character_version` | Version tracking | Start at `"1.0"` |

### Multi-line Text in JSON

All multi-line text fields (`description`, `personality`, `scenario`, `first_mes`, `mes_example`, `system_prompt`, `post_history_instructions`) must use `\n` for line breaks — **not literal newlines**. When constructing the JSON, escape every newline as `\n` and wrap the entire field value in double quotes.

`scenario` is **one** scenario, so its `\n` breaks stay inside it. A card that offers several scenarios separates them with `<BR>` instead — the only markup d-persona splits on — and each part becomes one row the F3 picker offers, as `characters/Chef.json` does.

---

## Creating PNG Cards — Three Methods

### Method 1: SillyTavern's Built-in Export (Recommended)

1. Open SillyTavern → Characters menu
2. Create a new character or import an existing `.json` card
3. Fill all fields using the mapping above from your `.md` file
4. Set the portrait image to the corresponding `.png` in `characters/`
5. Click **Export** — SillyTavern generates a valid PNG with embedded JSON

### Method 2: Programmatic Embedding (Python)

For batch creation or version-controlled card generation, use this approach. **Critical:** the text data inside the `chara` tEXt chunk must be base64-encoded to match SillyTavern's parser (`png-chunk-text`).

```python
import json
import struct
import zlib
import base64

def embed_chara_card(png_path, json_data, output_path):
    """Embed a chara_card_v2 JSON object into a PNG file's tEXt chunk (base64-encoded)."""
    with open(png_path, 'rb') as f:
        png_bytes = f.read()
    
    # Parse PNG chunks to find IEND position correctly
    pos = 8  # skip PNG signature
    iend_start = None
    
    while pos < len(png_bytes):
        if pos + 12 > len(png_bytes):
            break
        
        chunk_length = struct.unpack('>I', png_bytes[pos:pos+4])[0]
        chunk_type = png_bytes[pos+4:pos+8]
        
        if chunk_type == b'IEND':
            iend_start = pos
            break
        
        pos += 12 + chunk_length
    
    # Base64-encode the JSON (required by SillyTavern's PNGtext decoder)
    json_bytes = json.dumps(json_data, ensure_ascii=False).encode('utf-8')
    base64_encoded = base64.b64encode(json_bytes).decode('ascii')
    
    chunk_type = b'tEXt'
    keyword = b'chara\0'  # null-separated keyword
    text_bytes = base64_encoded.encode('ascii')
    
    # Build the tEXt chunk: length + type + data + CRC
    chunk_data = keyword + text_bytes
    chunk_length = struct.pack('>I', len(chunk_data))
    crc = struct.pack('>I', zlib.crc32(chunk_type + chunk_data) & 0xffffffff)
    text_chunk = chunk_length + chunk_type + chunk_data + crc
    
    # Insert BEFORE IEND, then write the card out
    with open(output_path, 'wb') as f:
        f.write(png_bytes[:iend_start] + text_chunk + png_bytes[iend_start:])

# Usage:
card_json = {
    "spec": "chara_card_v2",
    "spec_version": "2.0",
    "data": { ... }  # Fill from .md mapping above
}

embed_chara_card('characters/[Name].png', card_json, 'characters/[Name]_Card.png')
```

### Method 3: Browser-Based Editor (Quick Tweaks)

Use the [TavernSprite Character Card Editor](https://tavernsprite.com/tools/sillytavern-character-card-editor/) to decode an existing PNG card, edit fields in a browser UI, and re-export. Useful for post-creation adjustments without writing code or opening SillyTavern.

---

## Extracting JSON from Existing PNG Cards

If you need to read the embedded data from an already-created card, note that SillyTavern stores the JSON as **base64-encoded** text inside the `chara` keyword:

```bash
# Walk the PNG chunks, decode the chara tEXt chunk, print its JSON
python3 -c "
import struct, json, sys, base64
with open(sys.argv[1], 'rb') as f:
    data = f.read()
pos = 8  # skip the PNG signature
while pos + 12 <= len(data):
    length = struct.unpack('>I', data[pos:pos + 4])[0]
    kind = data[pos + 4:pos + 8]
    body = data[pos + 8:pos + 8 + length]
    if kind == b'tEXt':
        keyword, _, value = body.partition(b'\x00')
        if keyword == b'chara':
            print(json.dumps(json.loads(base64.b64decode(value)), indent=2))
            break
    pos += 12 + length
" characters/[Name]_Card.png
```

The walk steps by each chunk's declared length. Matching bytes with a regex instead runs past
the `chara` chunk into the CRC and the chunks that follow it, which is why a naive
`re.search(b'chara\x00(.+)', data)` fails on a real card.

Or use SillyTavern's built-in export: open the character in SillyTavern → click **Export as JSON** to pull the embedded data out.

---

## Workflow: From .md to PNG Card

Here is the complete step-by-step process for creating a new character card from an existing `.md` file:

### Step 1 — Extract Data from .md File

Open the character's `.md` file. Copy these sections verbatim into your JSON builder (manual, SillyTavern editor, or script):

1. **Name** → Title line
2. **Description** → "Character Description" paragraph
3. **Personality** → Combine `YOUR PERSONALITY`, `YOUR LIKES`, `YOUR DISLIKES`, and `YOUR PREFERENCES & DESIRES` from the System Prompt, using `\n\n` as separators
4. **System Prompt** → Full system prompt block (strip outer backticks)

### Step 2 — Write Scenario and First Message

Write the scenario and the first message for this character. If creating a new character:

- The `scenario` should describe how the user meets {{char}} naturally, with environmental details and the user's internal state
- The `first_mes` must include action descriptions in asterisks/parentheses AND quoted dialogue — it sets the tone for the entire roleplay
- Always write the scenario from the user's side of the meeting; the first message establishes the opening scene

### Step 3 — Build mes_example

Select 2–3 representative exchanges from the character's "Example Dialogue" section. Format:

```
<START>
{{user}}: [line]
{{char}}: [response with actions]

<START>
{{user}}: [next line]
{{char}}: [next response]
```

Join multiple examples with `\n\n` for JSON embedding.

### Step 4 — Set Metadata Fields

- `tags`: Derive from character archetype (see templates above)
- `creator_notes`: Write a one-line note about best roleplay style for this character
- `alternate_greetings`: Provide 1–2 alternative opening messages written in the same format as first_mes
- `character_version`: Start at `"1.0"`; increment when updating

### Step 5 — Validate JSON

Before embedding, validate your JSON:

```python
import json
with open('card.json') as f:
    card = json.load(f)
assert card['spec'] == 'chara_card_v2'
assert card['spec_version'] == '2.0'
assert all(k in card['data'] for k in ['name', 'description', 'personality', 'scenario', 'first_mes'])
print('Valid chara_card_v2')
```

### Step 6 — Embed into PNG

Use one of the three methods described above (SillyTavern Export, Python script, or browser editor). The resulting `.png` file should be saved to `characters/[Name]_Card.png`. **Important:** when using Method 2 (Python), the JSON must be base64-encoded before embedding — see the code example above.

---

## File Naming Convention

| File | Purpose | Location |
|------|---------|----------|
| `[Name].md` | Full character profile (physical description + roleplay data) | `characters/` |
| `[Name].png` | Portrait image only (no embedded JSON) | `characters/` |
| `[Name]_Card.png` | Complete card with embedded JSON data | `characters/` |
| `Me.md` / `Me.json` / `Me.png` | You: your name, what to tell the characters about you, and your own picture | `characters/` — never offered as a character |

The `_Card.png` file is the one you import into SillyTavern. The standalone `.md` and `.png` files remain as source material for future edits or regeneration.

### What d-persona scans

d-persona does not require that naming. It reads every `.json`, `.png` and `.md` file directly
in its character directory, one level deep, and sorts what it finds into the characters it
offers and the one card that is about you:

- A `.png` must carry a `chara` or `ccv3` chunk. A portrait-only image is reported as
  unreadable rather than shown as a card, so keep the plain `[Name].png` sources out of that
  directory. This project's character directory holds `characters/Chef.json` and
  `characters/Socratic Partner.md`, and no `.png` card.
- A `.json` card may be the V2 envelope above or a flat V1 card with the same field names at
  the top level. A JSON file that carries no card field at all is skipped and named, not
  listed as a character.
- A `.md` file is a persona: its whole body is the text the model reads, and its name is the
  file name without the extension. It carries no scenario, no picture, no post-history
  instructions, and no opening message.
- Cards use **path identity**. Files sharing a case-folded stem — the name without its
  extension, compared whatever its case — still collapse into a single card before any of them
  is parsed, and the extension picks the survivor: `.png`, then `.json`, then `.md`.
  SillyTavern exports one card as both a `.png` and a `.json`, and only the `.png` carries the
  picture, so the winner is decided by the container rather than by which file happened to
  parse. Equal-rank candidates sharing that stem use the lexicographically smaller path as a
  deterministic tie-break. Duplicate display names remain distinct cards, and picker selection
  and the active `*` marker use the path rather than the name. A broken `.png` is reported
  broken and its readable `.json` twin is not silently used instead.
- A card whose stem is `me` — `Me.md`, `Me.json`, `Me.png`, any case — is read and then kept
  aside from the list. It teaches the characters who they are talking to: d-persona reads its
  `name` (the name your turns carry, and what `{{user}}` becomes), its `description` (sent as
  an `About the user` block in the one system message; a blank one adds neither heading nor
  block) and its picture (the history's lower-left watermark), and reads nothing else from it —
  no personality, scenario, instructions, greeting. While one with a name of its own is in play
  the **F2** screen has no `Your name` row.

Interactive F3 scans are tracked background tasks in the event loop; input and replies keep
flowing, and an older scan result cannot overwrite a newer one. If a scan changes the Me
card/profile, the candidate agent is rebuilt before the new card is installed, so subsequent
requests use the new profile without clearing conversation history or session metrics.

d-persona expands `{{char}}` to the character's name in play — the card's `name`, or a `.md`
file's stem — and `{{user}}` to your name as the app settles it: a Me card's `name` while one
with a name of its own is in play, and `DP_USER_NAME` otherwise — in the prompt it sends and in
the picker and persona screens; the match is case-insensitive, and any other `{{...}}` is left
as written. The card name labels new agent turns; each committed turn keeps the actor label
from its commit time if the card or name changes later.

Which fields d-persona sends, and which it deliberately never reads, is listed in
[docs/CONFIGURATION.md](CONFIGURATION.md#characters-and-the-persona). `mes_example`,
`character_book`, `creator_notes`, `tags`, `creator` and `character_version` carry no
weight there; `post_history_instructions` does, folded into the end of the one system
message it sends.

---

## Common Pitfalls

1. **Literal newlines in JSON strings** — Every multi-line field must use `\n`, not actual line breaks. Invalid JSON = card won't import.
2. **Unescaped quotes inside strings** — Any `"` inside a field value must be escaped as `\"`. This is especially common in dialogue and description fields.
3. **Photorealistic images for expression-heavy characters** — PNG cards work with any image style, but if you plan to generate 28 expressions later (TavernSprite), anime/cartoon styles maintain consistency better than photorealism.
4. **Over-describing the subject in scenario text** — The card's `description` field already defines appearance; don't repeat physical details in `scenario` or `first_mes`. Focus on environment, mood, and interaction.
5. **One-sentence first messages** — A flat opener gives the AI almost nothing to work with. Include action descriptions AND dialogue that demonstrates speech patterns and relationship dynamics.
6. **Forgetting `\x00` separator in tEXt chunk** — The PNG `tEXt` chunk format requires a null byte between the keyword (`chara`) and the text data. Without it, SillyTavern won't parse the embedded JSON.
7. **Embedding raw JSON instead of base64-encoded** — SillyTavern's `png-chunk-text` decoder expects the `chara` keyword's value to be base64-encoded ASCII. If you embed raw UTF-8 JSON, the parser will try to decode it as base64 and produce garbage bytes that fail JSON.parse(). Always use `base64.b64encode()` before writing.
8. **Reading a card with a byte regex** — A card can carry its `chara` chunk before other chunks (a real card can follow its `chara` chunk with `ccv3` and `IEND`), so extract by walking chunk lengths as the snippet above does, not by searching for `chara\x00` to the end of the file.

---

## Tools & Resources

| Tool | Purpose | Link |
|------|---------|------|
| TavernSprite Card Editor | Browser-based PNG card editor — decode, edit, re-export | https://tavernsprite.com/tools/sillytavern-character-card-editor/ |
| SillyTavern Character Editor | Desktop/web app with full UI for building and editing cards | Built into SillyTavern (Characters menu) |
| TavernSprite Expressions | Generate all 28 expression sprites from one character image | https://tavernsprite.com/register |
| Python script (above) | Programmatic embedding of JSON into PNG files | Self-contained in this document |

---

## Quick Reference — chara_card_v2 Field Summary

| Field | Required | Content | Source |
|-------|----------|---------|--------|
| `spec` | Yes | Always `"chara_card_v2"` | Fixed |
| `spec_version` | Yes | Always `"2.0"` | Fixed |
| `data.name` | Yes | Character name | Title line |
| `data.description` | Yes | Who the character is (background, appearance, context) | "Character Description" paragraph |
| `data.personality` | Recommended | How {{char}} behaves; use `{{char}}` variable | System Prompt subsections |
| `data.scenario` | Recommended | Context/setting for roleplay | Meeting scenario |
| `data.first_mes` | Yes | Opening message — sets tone and relationship dynamic | First message with actions + dialogue |
| `data.alternate_greetings` | Optional | Additional opening messages offered after the card's own | Write in the same format as `first_mes` |
| `data.mes_example` | Recommended | Example dialogue teaching speech patterns | "Example Dialogue" section |
| `data.system_prompt` | Yes (standard); optional to d-persona, which falls back to `system_notes` | The full System Prompt (for roleplay AI) from the corresponding character's `.md` file | System Prompt block |
| `data.post_history_instructions` | Recommended | Instructions repeated after the conversation — in d-persona, folded into the end of the one system message | Closing "reply style" paragraph |
| `data.creator_notes` | Optional | Notes for humans (model tips, style advice) | Write per character |
| `data.creator` | Optional | Author or project identifier; carries no weight in d-persona | Write per card |
| `data.tags` | Optional | Labels for organization | Derive from archetype |
| `data.character_version` | Optional | Version string | Start at `"1.0"` |
| `data.extensions` | Optional | Application keys; d-persona reads `art` for a picture | base64 PNG under `art`, or the older top-level `data.art` |
| A Me card | Same standard, fewer fields read | Your own card, under the file stem `me` in any case: `name` labels your turns and expands `{{user}}`, `description` rides as the `About the user` block, `extensions.art` (or a `Me.png`) is the history's lower-left watermark. Its `personality`, `scenario`, `system_prompt`, `post_history_instructions`, `first_mes` and `alternate_greetings` are not read, and it is never offered on the F3 screen | `Me.md` body, `Me.json` card, or `Me.png` card |
