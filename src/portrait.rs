//! The portrait a character card carries, reduced to what a terminal can draw.
//!
//! A card's art is a PNG in whatever size and color type the artist's tool chose; a
//! terminal has four block glyphs and a grid of cells that are roughly twice as tall
//! as they are wide. This module is the reduction from one to the other and nothing
//! more: it decodes the art to a grid of luminance and alpha, then answers two
//! questions — how many cells a portrait may fill at its own ratio, and which glyph
//! belongs in a given cell. It never touches a buffer, so the whole thing is a pure
//! function of the bytes and the area, and a window resize costs the arithmetic it
//! needs and keeps no state of its own.
//!
//! Nothing here fails loudly. Art that is not a PNG, or is bigger than the cap, or
//! decodes to a shape this module does not read, is simply a card with no portrait:
//! the picture is decoration, and a character that loads outranks a portrait that
//! does not.

use std::io::{BufReader, Cursor};
use std::ops::Range;

use ratatui::layout::Rect;

/// Longest side, in pixels, the sampled grid keeps. No terminal samples more than
/// this — a braille cell reads 2 by 4 dots of the grid, and a window would have to be
/// enormous before one of its axes wanted past 256 — and stopping there means a
/// card's art costs the same memory whatever size it was drawn at.
const MAX_GRID_SIDE: u32 = 256;

/// Pixel area a card's art may cover before it is refused outright: roomy enough for
/// any card anyone actually ships, low enough that the cap is what says a poster is
/// not worth decoding into a watermark.
const MAX_SOURCE_PIXELS: u64 = 4_200_000;

/// How much taller a terminal cell is than it is wide. A portrait is measured in
/// square pixels and drawn in cells like these, so the two axes need different cell
/// counts or the face comes out stretched.
const CELL_ASPECT: u32 = 2;

/// Mean alpha below which a cell counts as empty. The silhouette's soft edge is where
/// the art fades out, and a glyph that faint is dirt over the text it sits in.
const ALPHA_FLOOR: u8 = 32;

/// The luminance each block glyph starts at, brightest first. The four differ only in
/// how much of the cell they fill, which is why the watermark reads in a terminal that
/// ignores color and paints no background: its depth is coverage, never hue.
const BANDS: [(u8, char); 4] = [(200, '█'), (128, '▓'), (64, '▒'), (24, '░')];

/// How many braille dots wide a cell is. The braille patterns pack two columns of four
/// dots into one glyph, and a dot is half a cell wide and a quarter of one tall — square,
/// in the same cell that makes the art's two axes need different counts. That is why the
/// dot grid needs no aspect correction of its own.
const BRAILLE_COLUMNS: u32 = 2;
/// How many braille dots tall a cell is; see [`BRAILLE_COLUMNS`].
const BRAILLE_ROWS: u32 = 4;
/// The bit each braille dot contributes, indexed by `row * BRAILLE_COLUMNS + column`:
/// the patterns number their dots down each column before moving to the next.
const BRAILLE_DOTS: [u8; 8] = [0x01, 0x08, 0x02, 0x10, 0x04, 0x20, 0x40, 0x80];
/// The braille pattern with no dots set; a cell's glyph is this plus its mask.
const BRAILLE_BASE: u32 = 0x2800;
/// The 8 by 8 ordered-dither matrix: every value from 0 to 63 exactly once, spread so
/// neighbouring dots rarely cross their threshold together. A braille dot is on when
/// the art under it is brighter than its own entry, so the dots of one cell carry
/// fractions of the cell's tone between them — the only way a single dim color can
/// show a gradient. Screen-anchored rather than art-anchored, so a resize does not
/// reshuffle the dots the two sizes share.
const BAYER: [[u8; 8]; 8] = [
    [0, 32, 8, 40, 2, 34, 10, 42],
    [48, 16, 56, 24, 50, 18, 58, 26],
    [12, 44, 4, 36, 14, 46, 6, 38],
    [60, 28, 52, 20, 62, 30, 54, 22],
    [3, 35, 11, 43, 1, 33, 9, 41],
    [51, 19, 59, 27, 49, 17, 57, 25],
    [15, 47, 7, 39, 13, 45, 5, 37],
    [63, 31, 55, 23, 61, 29, 53, 21],
];

/// One sampled point of the art: how bright, and how opaque, kept apart. Nothing
/// premultiplies the two, so a half-transparent mid-gray stays a half-transparent
/// mid-gray on its way to the glyph bands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Pixel {
    luminance: u8,
    alpha: u8,
}

/// A card's art as a grid of luminance and alpha, with the source dimensions kept
/// beside it because the ratio has to survive every resize the window goes through.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Portrait {
    /// Source width in pixels; the aspect ratio's numerator.
    width: u32,
    /// Source height in pixels; its denominator.
    height: u32,
    /// Grid width, never more than [`MAX_GRID_SIDE`] nor more than `width`.
    grid_width: u32,
    /// Grid height, never more than [`MAX_GRID_SIDE`] nor more than `height`.
    grid_height: u32,
    /// Row-major grid: `grid_height` rows of `grid_width` samples.
    grid: Box<[Pixel]>,
}

impl Portrait {
    /// Decode a card's art bytes. `None` for anything that is not a decodable PNG, for
    /// a frame with no pixels, and for one past [`MAX_SOURCE_PIXELS`]. An animated card
    /// yields its first frame and nothing else, which is the whole of what a still
    /// watermark could make use of anyway.
    #[must_use]
    pub fn from_png(bytes: &[u8]) -> Option<Portrait> {
        let mut decoder = png::Decoder::new(BufReader::new(Cursor::new(bytes)));
        // The decoder's own default is the identity transform, which would hand back
        // palette indices and sub-byte packed grays. EXPAND unfolds a paletted card to
        // RGB — to RGBA when a `tRNS` chunk marks some entries see-through — and a 1-,
        // 2- or 4-bit gray card to 8-bit gray; STRIP_16 folds a 16-bit card to one byte
        // a sample. That one call is what lets the sampling below ignore how the card
        // was encoded, and it is why no palette is ever looked up here.
        decoder.set_transformations(png::Transformations::normalize_to_color8());
        let mut reader = decoder.read_info().ok()?;
        // The declared size is weighed before a byte of the frame is allocated, so an
        // oversized card costs its header and nothing more.
        let (declared_width, declared_height) = reader.info().size();
        if source_too_large(declared_width, declared_height) {
            return None;
        }
        let mut frame = vec![0u8; reader.output_buffer_size()?];
        let decoded = reader.next_frame(&mut frame).ok()?;
        // EXPAND and STRIP_16 leave 8 bits as the only depth that can come back; the
        // check keeps that a fact read off the decoder rather than one assumed of it.
        if decoded.width == 0 || decoded.height == 0 || decoded.bit_depth != png::BitDepth::Eight {
            return None;
        }
        let (grid_width, grid_height) = grid_size(decoded.width, decoded.height);
        let grid = box_average(
            &frame[..decoded.buffer_size()],
            decoded.line_size,
            decoded.color_type,
            decoded.width,
            decoded.height,
            grid_width,
            grid_height,
        )?;
        Some(Portrait {
            width: decoded.width,
            height: decoded.height,
            grid_width,
            grid_height,
            grid,
        })
    }

    /// The cell block that shows all of this portrait at its own ratio inside `area`.
    ///
    /// The ratio is a physical one, and cells are not squares: a cell is
    /// [`CELL_ASPECT`] times taller than wide, so a block of `cells_w` by `cells_h`
    /// covers ground whose width-to-height is `(cells_w / cells_h) / CELL_ASPECT`.
    /// Setting that equal to the art's own `width / height` and solving for the columns
    /// gives:
    ///
    /// ```text
    /// cells_w = cells_h * width * CELL_ASPECT / height
    /// ```
    ///
    /// The aspect multiplies rather than divides, because the cell is half a square:
    /// measured in cells, the tall axis of the art is worth twice as little ground as
    /// the wide one, so it has to be doubled before it can be counted. A square card
    /// therefore takes twice as many columns as rows — the one case that makes the
    /// direction obvious.
    ///
    /// The height is taken from the area and the width derived from it; when that width
    /// will not fit, the width is taken from the area and the height derived by the same
    /// relation inverted, `cells_h = cells_w * height / (width * CELL_ASPECT)`. Either
    /// way one axis touches the limit it was measured against and neither is stretched
    /// to reach it. `None` when the area is too small — or the ratio too extreme — for
    /// even one cell.
    #[must_use]
    pub fn fit_cells(&self, area: Rect) -> Option<(u16, u16)> {
        if area.width == 0 || area.height == 0 {
            return None;
        }
        let (wide, tall) = (u64::from(self.width), u64::from(self.height));
        let aspect = u64::from(CELL_ASPECT);
        // Height first: a portrait is nearly always the tall axis of a chat window, so
        // this is the branch that decides the common case. Both products are u64 and
        // each is bounded by `u16::MAX * MAX_SOURCE_PIXELS * CELL_ASPECT`, far inside
        // the range, so no intermediate can overflow and no division is guarded.
        let from_height = u64::from(area.height) * wide * aspect / tall;
        let (cells_w, cells_h) = if from_height <= u64::from(area.width) {
            (from_height, u64::from(area.height))
        } else {
            (
                u64::from(area.width),
                u64::from(area.width) * tall / (wide * aspect),
            )
        };
        if cells_w == 0 || cells_h == 0 {
            return None;
        }
        Some((u16::try_from(cells_w).ok()?, u16::try_from(cells_h).ok()?))
    }

    /// The glyph for the cell at (`cell_x`, `cell_y`) of a `cells_w` by `cells_h`
    /// rendering whose top-left cell sits at (`origin_x`, `origin_y`) — both in the same
    /// coordinate space the cell is named in, so a caller can ask about cells by where
    /// they actually are rather than by their offset in the rendering.
    ///
    /// A cell covers the grid points between its two edges: a rendering wider than the
    /// grid repeats points and a narrower one averages several, which is what keeps a
    /// portrait legible across a terminal's handful of dozen columns. A cell outside the
    /// rendering, or one whose art is fainter than [`ALPHA_FLOOR`], is `None` so the
    /// blank cell — and whatever the text left there — shows through untouched.
    #[must_use]
    pub fn glyph_at(
        &self,
        cell_x: u32,
        cell_y: u32,
        origin_x: u32,
        origin_y: u32,
        cells_w: u32,
        cells_h: u32,
    ) -> Option<char> {
        let (columns, rows) =
            self.cell_box(cell_x, cell_y, origin_x, origin_y, cells_w, cells_h)?;
        let (luminance, alpha) = self.mean(&columns, &rows)?;
        if alpha < ALPHA_FLOOR {
            return None;
        }
        band(luminance)
    }

    /// The braille pattern for the cell at (`cell_x`, `cell_y`), addressed like
    /// [`Portrait::glyph_at`].
    ///
    /// The cell is split into the 2 by 4 square dots of a braille pattern, each dot
    /// reading its own share of the grid, and a dot is lit when the art under it is
    /// brighter than its entry in [`BAYER`]. That does two things one glyph per cell
    /// cannot: it sharpens the rendering eight-fold, because a dot is a quarter of the
    /// cell's height and half its width, and it turns a single dim foreground into a
    /// halftone, because neighbouring dots cross a threshold at slightly different
    /// tones and so carry fractions of a cell's brightness between them.
    ///
    /// The two channels are folded before the threshold rather than gating it: alpha
    /// scales the tone, so the silhouette's soft edge thins out into fewer lit dots
    /// instead of ending in a cutout. A dot whose art is fainter than [`ALPHA_FLOOR`]
    /// is dark whatever its brightness, and a cell with no dot lit is `None`, so the
    /// text behind it stays untouched.
    #[must_use]
    pub fn braille_at(
        &self,
        cell_x: u32,
        cell_y: u32,
        origin_x: u32,
        origin_y: u32,
        cells_w: u32,
        cells_h: u32,
    ) -> Option<char> {
        let (columns, rows) =
            self.cell_box(cell_x, cell_y, origin_x, origin_y, cells_w, cells_h)?;
        let mut mask = 0u8;
        for dy in 0..BRAILLE_ROWS {
            for dx in 0..BRAILLE_COLUMNS {
                let dot_columns = dot_range(&columns, dx, BRAILLE_COLUMNS);
                let dot_rows = dot_range(&rows, dy, BRAILLE_ROWS);
                let Some((luminance, alpha)) = self.mean(&dot_columns, &dot_rows) else {
                    continue;
                };
                if alpha < ALPHA_FLOOR {
                    continue;
                }
                let tone = u16::from(luminance) * u16::from(alpha) / u16::from(u8::MAX);
                let threshold =
                    dither_threshold(cell_x * BRAILLE_COLUMNS + dx, cell_y * BRAILLE_ROWS + dy);
                if tone > u16::from(threshold) {
                    mask |= BRAILLE_DOTS[usize::try_from(dy * BRAILLE_COLUMNS + dx).unwrap_or(0)];
                }
            }
        }
        if mask == 0 {
            return None;
        }
        char::from_u32(BRAILLE_BASE + u32::from(mask))
    }

    /// The grid columns and rows the cell at (`cell_x`, `cell_y`) of a `cells_w` by
    /// `cells_h` rendering covers. A cell outside the rendering is `None`.
    fn cell_box(
        &self,
        cell_x: u32,
        cell_y: u32,
        origin_x: u32,
        origin_y: u32,
        cells_w: u32,
        cells_h: u32,
    ) -> Option<(Range<u32>, Range<u32>)> {
        if cells_w == 0 || cells_h == 0 {
            return None;
        }
        let column = cell_x.checked_sub(origin_x)?;
        let row = cell_y.checked_sub(origin_y)?;
        if column >= cells_w || row >= cells_h {
            return None;
        }
        Some((
            box_start(column, cells_w, self.grid_width)..box_end(column, cells_w, self.grid_width),
            box_start(row, cells_h, self.grid_height)..box_end(row, cells_h, self.grid_height),
        ))
    }

    /// The mean luminance and alpha of the grid points in `columns` by `rows`, both
    /// averaged separately and unweighted, so a half-transparent midpoint stays one on
    /// its way to a glyph. An empty rectangle means the grid holds no such point.
    fn mean(&self, columns: &Range<u32>, rows: &Range<u32>) -> Option<(u8, u8)> {
        let stride = usize::try_from(self.grid_width).ok()?;
        let mut luminance = 0u64;
        let mut alpha = 0u64;
        let mut count = 0u64;
        for y in rows.clone() {
            let base = usize::try_from(y).ok()?.checked_mul(stride)?;
            for x in columns.clone() {
                let pixel = *self.grid.get(base.checked_add(usize::try_from(x).ok()?)?)?;
                luminance += u64::from(pixel.luminance);
                alpha += u64::from(pixel.alpha);
                count += 1;
            }
        }
        if count == 0 {
            return None;
        }
        Some((average(luminance, count), average(alpha, count)))
    }

    /// A portrait whose grid is already known, for tests that need a shape they can
    /// predict without encoding a PNG first to get one.
    #[cfg(test)]
    pub(crate) fn solid(
        width: u32,
        height: u32,
        grid_width: u32,
        grid_height: u32,
        luminance: u8,
        alpha: u8,
    ) -> Portrait {
        let cells =
            usize::try_from(grid_width).unwrap_or(0) * usize::try_from(grid_height).unwrap_or(0);
        Portrait {
            width,
            height,
            grid_width,
            grid_height,
            grid: vec![Pixel { luminance, alpha }; cells].into_boxed_slice(),
        }
    }

    /// A portrait whose grid is given point by point, for tests that need shapes a
    /// single luminance cannot express — the dots of one braille cell among them.
    /// `samples` is row-major, one `(luminance, alpha)` pair per grid point.
    #[cfg(test)]
    pub(crate) fn sampled(
        width: u32,
        height: u32,
        grid_width: u32,
        grid_height: u32,
        samples: &[(u8, u8)],
    ) -> Portrait {
        Portrait {
            width,
            height,
            grid_width,
            grid_height,
            grid: samples
                .iter()
                .map(|&(luminance, alpha)| Pixel { luminance, alpha })
                .collect(),
        }
    }
}

/// Whether a `width` by `height` frame is past [`MAX_SOURCE_PIXELS`]. The product is
/// taken in u64 because two u32 dimensions cannot overflow it, so the cap is weighed
/// against the area the header actually claims and never against a wrapped one.
#[must_use]
fn source_too_large(width: u32, height: u32) -> bool {
    u64::from(width) * u64::from(height) > MAX_SOURCE_PIXELS
}

/// The grid a `width` by `height` frame is reduced to: the long side at
/// [`MAX_GRID_SIDE`], or the frame's own size when that is smaller, and the other side
/// scaled by the same ratio. A card already smaller than the grid is left alone, so the
/// reduction never invents pixels it would then have to interpolate.
#[must_use]
fn grid_size(width: u32, height: u32) -> (u32, u32) {
    let long_side = width.max(height).max(1);
    let long = long_side.min(MAX_GRID_SIDE);
    let scaled = |side: u32| {
        u32::try_from(u64::from(side) * u64::from(long) / u64::from(long_side))
            .unwrap_or(1)
            .max(1)
    };
    (scaled(width), scaled(height))
}

/// Reduce a decoded frame to a `grid_width` by `grid_height` grid.
///
/// Every grid point is the box average of the source pixels it covers, and the two
/// channels are averaged separately and unweighted: a cell that is half bright subject
/// and half empty background reads out as a lighter band at half alpha, which is what a
/// silhouette fading into the text behind it should look like. Weighting luminance by
/// alpha instead would carry the subject's full brightness all the way out to the edge
/// of its own fade.
fn box_average(
    frame: &[u8],
    line_size: usize,
    color_type: png::ColorType,
    width: u32,
    height: u32,
    grid_width: u32,
    grid_height: u32,
) -> Option<Box<[Pixel]>> {
    let samples = color_type.samples();
    let points = usize::try_from(grid_width)
        .ok()?
        .checked_mul(usize::try_from(grid_height).ok()?)?;
    let mut grid: Vec<Pixel> = Vec::with_capacity(points);
    for gy in 0..grid_height {
        let y = box_start(gy, grid_height, height)..box_end(gy, grid_height, height);
        for gx in 0..grid_width {
            let x = box_start(gx, grid_width, width)..box_end(gx, grid_width, width);
            let mut luminance = 0u64;
            let mut alpha = 0u64;
            let mut count = 0u64;
            for row in frame
                .chunks_exact(line_size)
                .skip(usize::try_from(y.start).ok()?)
                .take(y.len())
            {
                for pixel in row
                    .chunks_exact(samples)
                    .skip(usize::try_from(x.start).ok()?)
                    .take(x.len())
                {
                    let (luma, opacity) = luminance_alpha(color_type, pixel)?;
                    luminance += u64::from(luma);
                    alpha += u64::from(opacity);
                    count += 1;
                }
            }
            // A grid point with no pixels under it means the grid and the frame disagree
            // about size, which is a card this module does not draw.
            if count == 0 {
                return None;
            }
            grid.push(Pixel {
                luminance: average(luminance, count),
                alpha: average(alpha, count),
            });
        }
    }
    Some(grid.into_boxed_slice())
}

/// One decoded pixel as luminance and alpha. Once EXPAND has run the decoder leaves four
/// shapes only — gray, gray+alpha, RGB, RGBA — so this is the single place a color type
/// is read, and a fifth shape is a card with no portrait rather than a wrong one.
#[must_use]
fn luminance_alpha(color_type: png::ColorType, pixel: &[u8]) -> Option<(u8, u8)> {
    use png::ColorType;
    match (color_type, pixel) {
        (ColorType::Grayscale, [gray]) => Some((*gray, u8::MAX)),
        (ColorType::GrayscaleAlpha, [gray, alpha]) => Some((*gray, *alpha)),
        (ColorType::Rgb, [red, green, blue]) => Some((rec601(*red, *green, *blue), u8::MAX)),
        (ColorType::Rgba, [red, green, blue, alpha]) => Some((rec601(*red, *green, *blue), *alpha)),
        _ => None,
    }
}

/// Rec.601 luma in u8 fixed point: the weights sum to 256, so the result is one shift
/// and no float anywhere. Green carries the largest weight because that is what the eye
/// reads as brightness, and a watermark built from anything else loses the shading that
/// makes a face a face.
#[must_use]
fn rec601(red: u8, green: u8, blue: u8) -> u8 {
    let sum = u32::from(red) * 77 + u32::from(green) * 150 + u32::from(blue) * 29 + 128;
    u8::try_from(sum >> 8).unwrap_or(u8::MAX)
}

/// First grid point of the `index`-th of `boxes` divisions of `total`. Cell edges land
/// on whole grid points, which is what lets a rendering both wider and narrower than the
/// grid still sample it evenly.
#[must_use]
fn box_start(index: u32, boxes: u32, total: u32) -> u32 {
    u32::try_from(u64::from(index) * u64::from(total) / u64::from(boxes)).unwrap_or(total)
}

/// The end of that division, exclusive, and never equal to its start: a cell narrower
/// than one grid point still samples that one point rather than nothing at all.
#[must_use]
fn box_end(index: u32, boxes: u32, total: u32) -> u32 {
    let start = box_start(index, boxes, total);
    let stop = u32::try_from((u64::from(index) + 1) * u64::from(total) / u64::from(boxes))
        .unwrap_or(total);
    stop.max(start + 1).min(total)
}

/// The mean of `count` samples, rounded to nearest: a box average that always rounded
/// down would shade the whole portrait a step darker the more it was downsampled.
#[must_use]
fn average(sum: u64, count: u64) -> u8 {
    u8::try_from((sum + count / 2) / count).unwrap_or(u8::MAX)
}

/// The part of a cell's `cell` grid range that one of `count` dots covers, in the
/// same spirit as [`box_start`]/[`box_end`]: edges land on whole grid points, and a
/// range shorter than `count` still gives every dot at least one point to read.
#[must_use]
fn dot_range(cell: &Range<u32>, index: u32, count: u32) -> Range<u32> {
    let length = cell.end.saturating_sub(cell.start);
    if length == 0 || count == 0 {
        return cell.clone();
    }
    let start = cell.start + length * index / count;
    let stop = (cell.start + length * (index + 1) / count).max(start + 1);
    start..stop
}

/// The threshold the dot at screen dot (`x`, `y`) is compared against: its [`BAYER`]
/// entry spread over the full byte range, so the darkest entry still lights a dot a
/// hair above black and the brightest leaves one unlit a hair below white.
#[must_use]
fn dither_threshold(x: u32, y: u32) -> u8 {
    let row = BAYER[usize::try_from(y % 8).unwrap_or(0)];
    let value = row[usize::try_from(x % 8).unwrap_or(0)];
    value * 4 + 2
}

/// The glyph a mean luminance is drawn with, or `None` for a cell too dark to be
/// anything but the background showing through.
#[must_use]
fn band(luminance: u8) -> Option<char> {
    BANDS
        .iter()
        .find(|(floor, _)| luminance >= *floor)
        .map(|(_, glyph)| *glyph)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Encode a PNG in the shapes a card arrives in, so the decoder is exercised on
    /// bytes this crate wrote rather than on a fixture nobody can read.
    fn png_fixture(color: png::ColorType, width: u32, height: u32, pixels: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut encoder = png::Encoder::new(&mut out, width, height);
        encoder.set_color(color);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().expect("a header is written");
        writer
            .write_image_data(pixels)
            .expect("the pixels are written");
        writer.finish().expect("the file is closed");
        out
    }

    /// Opaque neutrals as RGBA — red, green and blue all equal, so Rec.601 hands back
    /// the sample it was given and every test below knows the luminance going in.
    fn gray_row(levels: &[u8]) -> Vec<u8> {
        levels
            .iter()
            .flat_map(|&level| [level, level, level, u8::MAX])
            .collect()
    }

    /// The glyphs a portrait yields across a `cells_w` by 1 rendering of itself.
    fn row_glyphs(portrait: &Portrait, cells_w: u32) -> Vec<Option<char>> {
        (0..cells_w)
            .map(|column| portrait.glyph_at(column, 0, 0, 0, cells_w, 1))
            .collect()
    }

    #[test]
    fn a_gray_gradient_round_trips_to_the_band_it_was_drawn_with() {
        // A step either side of every threshold, plus the dark end that gets no glyph.
        let levels = [255u8, 200, 199, 128, 127, 64, 63, 24, 23, 0];
        let bytes = png_fixture(png::ColorType::Rgba, 10, 1, &gray_row(&levels));

        let portrait = Portrait::from_png(&bytes).expect("the fixture decodes");
        assert_eq!(portrait.width, 10);
        assert_eq!(portrait.height, 1);
        assert_eq!(
            row_glyphs(&portrait, 10),
            vec![
                Some('█'),
                Some('█'),
                Some('▓'),
                Some('▓'),
                Some('▒'),
                Some('▒'),
                Some('░'),
                Some('░'),
                None,
                None
            ]
        );
    }

    #[test]
    fn a_gray_card_without_alpha_is_opaque_art() {
        let gray = png_fixture(png::ColorType::Grayscale, 3, 1, &[255, 100, 10]);

        let portrait = Portrait::from_png(&gray).expect("a gray card decodes");
        assert_eq!(
            row_glyphs(&portrait, 3),
            vec![Some('█'), Some('▒'), None],
            "no alpha channel means every cell is painted, not every cell skipped",
        );
    }

    #[test]
    fn a_palette_card_is_expanded_before_it_is_sampled() {
        // A paletted card is exactly what the decoder would hand back as raw indices if
        // the EXPAND transform had not been asked for, so this is the test that the
        // index never reaches the sampling.
        let mut out = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut out, 2, 1);
            encoder.set_color(png::ColorType::Indexed);
            encoder.set_depth(png::BitDepth::Eight);
            encoder.set_palette(&[0, 0, 0, 255, 255, 255]);
            let mut writer = encoder.write_header().expect("a header is written");
            writer
                .write_image_data(&[0, 1])
                .expect("the indices are written");
            writer.finish().expect("the file is closed");
        }

        let portrait = Portrait::from_png(&out).expect("a paletted card decodes");
        assert_eq!(
            row_glyphs(&portrait, 2),
            vec![None, Some('█')],
            "the palette entry, not its index, decides the glyph",
        );
    }

    #[test]
    fn an_alpha_mask_leaves_the_transparent_cells_blank() {
        // One luminance throughout, so only the alpha channel can be what changes.
        let pixels: Vec<u8> = [0u8, 31, 32, 255]
            .iter()
            .flat_map(|&alpha| [255, 255, 255, alpha])
            .collect();
        let bytes = png_fixture(png::ColorType::Rgba, 4, 1, &pixels);

        let portrait = Portrait::from_png(&bytes).expect("the mask decodes");
        assert_eq!(
            row_glyphs(&portrait, 4),
            vec![None, None, Some('█'), Some('█')],
            "the floor is the first alpha that counts as art",
        );
    }

    #[test]
    fn a_cell_averages_the_grid_points_it_covers() {
        // A checkerboard: no single pixel is mid-gray, but every box of four is, and
        // that is the band a rendering a quarter the grid's height has to show.
        let levels = [255u8, 0, 255, 0, 0, 255, 0, 255];
        let bytes = png_fixture(png::ColorType::Rgba, 2, 4, &gray_row(&levels));

        let portrait = Portrait::from_png(&bytes).expect("the checkerboard decodes");
        assert_eq!(
            row_glyphs(&portrait, 4),
            vec![Some('▓'), Some('▓'), Some('▓'), Some('▓')],
            "four cells over an eight-row grid each average a light and a dark pixel",
        );
    }

    #[test]
    fn a_cell_outside_the_rendering_has_no_glyph() {
        let portrait =
            Portrait::from_png(&png_fixture(png::ColorType::Rgba, 1, 1, &gray_row(&[255])))
                .expect("the dot decodes");

        assert_eq!(
            portrait.glyph_at(0, 0, 1, 0, 2, 1),
            None,
            "left of the origin"
        );
        assert_eq!(
            portrait.glyph_at(2, 0, 0, 0, 2, 1),
            None,
            "past the last cell"
        );
        assert_eq!(portrait.glyph_at(1, 0, 0, 0, 2, 1), Some('█'), "inside it");
    }

    /// The braille dot a mask names, as the glyph a cell would draw.
    fn braille(mask: u8) -> char {
        char::from_u32(BRAILLE_BASE + u32::from(mask)).expect("every mask is a pattern")
    }

    /// The dots a braille cell lights, so a test can count them rather than name the
    /// pattern they add up to.
    fn dots(glyph: Option<char>) -> u32 {
        glyph.map_or(0, |glyph| (u32::from(glyph) - BRAILLE_BASE).count_ones())
    }

    #[test]
    fn a_braille_cell_lays_its_dots_out_two_by_four() {
        // The top-left dot of the pattern is the only bright point of the grid, so the
        // glyph that comes back is that dot's bit and nothing else — the one assertion
        // that pins the layout the braille standard numbers its dots in.
        let mut samples = vec![(0u8, 255u8); 2 * 4];
        samples[0] = (255, 255);
        let portrait = Portrait::sampled(2, 4, 2, 4, &samples);

        assert_eq!(portrait.braille_at(0, 0, 0, 0, 1, 1), Some(braille(0x01)));

        let mut samples = vec![(0u8, 255u8); 2 * 4];
        samples[7] = (255, 255);
        let portrait = Portrait::sampled(2, 4, 2, 4, &samples);
        assert_eq!(
            portrait.braille_at(0, 0, 0, 0, 1, 1),
            Some(braille(0x80)),
            "the bottom-right dot is the last bit",
        );
    }

    #[test]
    fn each_braille_row_samples_its_own_quarter_of_the_cell() {
        // A cell over a four-by-eight grid: the top half is white, the bottom black. The
        // two upper dot rows are lit and the two lower ones are not, which is the whole
        // claim of the eight-fold resolution — a dot reads a quarter of the cell, not
        // the cell.
        let samples: Vec<(u8, u8)> = (0..8)
            .flat_map(|row| (0..4).map(move |_| if row < 4 { (255, 255) } else { (0, 255) }))
            .collect();
        let portrait = Portrait::sampled(4, 8, 4, 8, &samples);

        assert_eq!(
            portrait.braille_at(0, 0, 0, 0, 1, 1),
            Some(braille(0x01 | 0x02 | 0x08 | 0x10)),
            "the top two dot rows, and only those",
        );
    }

    #[test]
    fn bright_art_fills_every_dot_and_dark_or_faint_art_paints_none() {
        let white = Portrait::solid(8, 8, 8, 8, 255, 255);
        assert_eq!(
            white.braille_at(0, 0, 0, 0, 1, 1),
            Some(braille(0xFF)),
            "opaque white exceeds the brightest threshold under every dot",
        );

        let black = Portrait::solid(8, 8, 8, 8, 0, 255);
        assert_eq!(black.braille_at(0, 0, 0, 0, 1, 1), None, "no tone, no dots");

        let faint = Portrait::solid(8, 8, 8, 8, 255, 0);
        assert_eq!(
            faint.braille_at(0, 0, 0, 0, 1, 1),
            None,
            "transparent art is not ink, however bright",
        );
        assert_eq!(
            white.braille_at(1, 0, 0, 0, 1, 1),
            None,
            "and a cell outside the rendering has no dots either",
        );
    }

    #[test]
    fn the_dither_carries_a_tone_between_the_dots_of_one_cell() {
        // A tone well under half, opaque, over a grid one point per dot: the dots of a
        // cell must come out mixed — some lit, some not — where a threshold shared by
        // all eight could only give a wholly lit cell or an empty one, a picture of
        // nine tones. Each of the matrix's 64 entries appears once per 8-by-8 tile and
        // every entry is seen eight times across this 8-by-8 cells of dots, so the
        // fraction that clears the tone is that tone itself: 60 of 255, exactly.
        let portrait = Portrait::solid(64, 64, 8, 8, 60, 255);
        let mut lit = 0;
        let mut masks = std::collections::HashSet::new();
        for row in 0..8 {
            for column in 0..8 {
                let glyph = portrait.braille_at(column, row, 0, 0, 8, 8);
                lit += dots(glyph);
                masks.insert(glyph);
            }
        }

        assert_eq!(
            lit,
            8 * 8 * 8 * 15 / 64,
            "the tone as a fraction of the dots"
        );
        assert!(
            masks.len() > 1,
            "one shared mask would mean the tone is quantized per cell, not per dot",
        );
    }

    /// The physical property a fit exists to satisfy: a block of `cells_w` by `cells_h`
    /// cells, each [`CELL_ASPECT`] times taller than wide, covers ground with the art's
    /// own proportions — `(cells_w / cells_h) / CELL_ASPECT` equals `wide / tall`.
    /// Rounding to whole cells leaves at most one column of slack when the height binds
    /// and one row — worth `want` columns — when the width does, so the tolerance is the
    /// larger of the two over the rows drawn. Asserting this, rather than the numbers the
    /// formula happens to emit, is what fails both wrong directions of the aspect:
    /// dividing where the cell's shape says to multiply puts a square card at a quarter
    /// of its true width, and multiplying where it says to divide at four times.
    fn physical_ratio_holds(wide: u32, tall: u32, cells: (u16, u16), area: Rect) {
        let (cells_w, cells_h) = cells;
        let want = f64::from(wide) * f64::from(CELL_ASPECT) / f64::from(tall);
        let got = f64::from(cells_w) / f64::from(cells_h);
        let slack = want.max(1.0) / f64::from(cells_h);
        assert!(
            (got - want).abs() <= slack,
            "{wide}x{tall} art in {area:?}: {cells_w}x{cells_h} cells is a physical ratio \
             of {got}, want {want}",
        );
        assert!(
            cells_w == area.width || cells_h == area.height,
            "one axis must reach the limit it was measured against: {area:?}",
        );
        assert!(
            cells_w <= area.width && cells_h <= area.height,
            "the block never leaves the area it was measured in: {area:?}",
        );
    }

    #[test]
    fn fit_fills_the_height_when_the_width_fits() {
        // A card shaped like a person, 512x768, in a chat window 100 columns by 28 rows:
        // the height binds, and the columns it earns are those rows doubled for the
        // cell's shape and scaled by the art — 28 * 512 * 2 / 768 = 37.
        let seraphina = Portrait::solid(512, 768, 8, 8, 200, 255);
        let area = Rect::new(0, 0, 100, 28);

        assert_eq!(seraphina.fit_cells(area), Some((37, 28)));
        physical_ratio_holds(512, 768, (37, 28), area);

        let square = Portrait::solid(100, 100, 1, 1, 255, 255);
        assert_eq!(
            square.fit_cells(Rect::new(0, 0, 80, 20)),
            Some((40, 20)),
            "a square takes twice as many columns as rows, because a cell is half a square",
        );
    }

    #[test]
    fn fit_clamps_the_width_and_re_derives_the_height() {
        let square = Portrait::solid(100, 100, 1, 1, 255, 255);

        assert_eq!(
            square.fit_cells(Rect::new(0, 0, 40, 28)),
            Some((40, 20)),
            "the clamp gives 40 * 100 / (100 * 2) rows, not twice as many",
        );
        assert_eq!(square.fit_cells(Rect::new(0, 0, 4, 40)), Some((4, 2)));

        let banner = Portrait::solid(2000, 100, 1, 1, 255, 255);
        assert_eq!(
            banner.fit_cells(Rect::new(0, 0, 80, 20)),
            Some((80, 2)),
            "a twenty-to-one banner spends the whole width on two rows",
        );
        assert_eq!(
            banner.fit_cells(Rect::new(0, 0, 10, 20)),
            None,
            "ten columns cannot hold that banner without stretching it",
        );
    }

    #[test]
    fn fit_keeps_the_ratio_at_every_shape_of_area() {
        for (wide, tall) in [(512, 768), (768, 512), (512, 512), (100, 400), (400, 100)] {
            for (width, height) in [(100, 28), (40, 28), (20, 10), (200, 60), (8, 40)] {
                let portrait = Portrait::solid(wide, tall, 4, 4, 255, 255);
                let area = Rect::new(0, 0, width, height);
                let cells = portrait
                    .fit_cells(area)
                    .expect("every art shape here has room in every area shape");
                physical_ratio_holds(wide, tall, cells, area);
            }
        }
    }

    #[test]
    fn fit_touches_one_limit_and_gives_up_when_there_is_no_room() {
        let square = Portrait::solid(100, 100, 1, 1, 255, 255);

        for area in [
            Rect::new(0, 0, 80, 20),
            Rect::new(0, 0, 4, 40),
            Rect::new(3, 2, 7, 30),
        ] {
            let cells = square
                .fit_cells(area)
                .expect("a square fits anything with room in it");
            physical_ratio_holds(100, 100, cells, area);
        }

        assert_eq!(square.fit_cells(Rect::ZERO), None, "no cells, no portrait");
        assert_eq!(square.fit_cells(Rect::new(0, 0, 0, 20)), None);
        assert_eq!(square.fit_cells(Rect::new(0, 0, 20, 0)), None);

        // A ratio no area of this shape holds at even one cell: better no portrait than
        // a single cell standing in for a poster.
        let hairline = Portrait::solid(10, 4000, 1, 1, 255, 255);
        assert_eq!(hairline.fit_cells(Rect::new(0, 0, 80, 20)), None);
    }

    #[test]
    fn a_downsampled_grid_never_exceeds_the_side_it_is_capped_at() {
        assert_eq!(
            grid_size(4096, 1024),
            (256, 64),
            "the ratio survives the cap"
        );
        assert_eq!(grid_size(1024, 4096), (64, 256));
        assert_eq!(
            grid_size(7, 3),
            (7, 3),
            "a card smaller than the grid is left exactly as it is",
        );
        assert_eq!(
            grid_size(1, 1000),
            (1, 256),
            "a thin card never loses its only column"
        );
    }

    #[test]
    fn art_that_is_not_a_usable_png_is_no_portrait() {
        assert!(Portrait::from_png(b"").is_none(), "nothing to decode");
        assert!(Portrait::from_png(b"GIF89a").is_none(), "not even a PNG");
        assert!(
            Portrait::from_png(&[0x89, b'P', b'N', b'G', 0, 0, 0, 0]).is_none(),
            "a truncated PNG is a decode error, not a panic",
        );
    }

    #[test]
    fn a_frame_past_the_cap_is_refused_without_being_decoded() {
        assert!(
            source_too_large(4096, 4096),
            "16.7 million pixels is a poster"
        );
        assert!(
            !source_too_large(2000, 2100),
            "4.2 million is the ceiling, inclusive"
        );
        assert!(
            source_too_large(u32::MAX, u32::MAX),
            "the product is taken wide, so a crafted header cannot wrap into a thumbnail",
        );
    }

    #[test]
    fn rec601_of_a_neutral_is_that_neutral() {
        // The weights sum to 256, so a neutral pixel keeps its own value exactly.
        for level in [0u8, 24, 64, 128, 200, 255] {
            assert_eq!(rec601(level, level, level), level);
        }
        assert_eq!(
            rec601(255, 0, 0),
            77,
            "red is the lightest of the three primaries"
        );
        assert_eq!(
            rec601(0, 255, 0),
            149,
            "green nearly reaches its own weight"
        );
        assert_eq!(rec601(0, 0, 255), 29);
    }
}
