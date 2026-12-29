#!/usr/bin/env python3
"""Patch the glyphs of the four DB48X sparse_font .cc files.

HelpFont and ReducedFont use the hand-drawn glyphs in dm48_pixel_glyphs.py;
StackFont and EditorFont are rendered from a TTF/OTF and fitted to the pixel grid,
except the few letters drawn in STACK and EDITOR.
Lines, blocks, circles and triangles come from dm48_symbols.py in all four, and
accented letters are composed from a letter and its marks.

The few pictograms left over (zodiac, chess, ...) keep their FogSans pixels. Every
replacement sits on the original baseline and the exponents, menu markers and
fraction bar keep their original boxes, so layouts do not move.

The fonts also get slanted letters and digits for names (dm48_slanted.py), at
OFFSET + the character.
"""
import argparse
import itertools
import multiprocessing
import os
import re
import subprocess
import unicodedata
import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont
from dm48_pixel_glyphs import (EDITOR, STACK, HELP, HELP_MARKS, HELP_SMALL,
                               REDUCED, REDUCED_MARKS, REDUCED_SMALL)
from dm48_slanted import LAST, OFFSET, RUN, pieces as parts, slanted
from dm48_symbols import BOXED, SHAPES, boxed, circle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read_uleb(buf, i):
    v = 0
    s = 0
    while True:
        b = buf[i]
        i += 1
        v |= (b & 0x7F) << s
        if not (b & 0x80):
            return v, i
        s += 7


def read_sleb(buf, i):
    v = 0
    s = 0
    while True:
        b = buf[i]
        i += 1
        v |= (b & 0x7F) << s
        s += 7
        if not (b & 0x80):
            if b & 0x40:
                v -= 1 << s
            return v, i


def write_uleb(v):
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return out


def write_sleb(v):
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if (v == 0 and not (b & 0x40)) or (v == -1 and (b & 0x40)):
            out.append(b)
            return out
        out.append(b | 0x80)


def parse_sparse_cc(text):
    m_name = re.search(r"const unsigned char (\w+)_sparse_font_data\[", text)
    font_name = m_name.group(1)
    m_arr = re.search(r"\{([^}]+)\}", text)
    # Skip the two symbolic ID bytes at the start
    raw_tokens = re.findall(r"0x[0-9A-Fa-f]+", m_arr.group(1))
    # First two bytes in the file are ID_sparse_font (2 bytes), raw_tokens starts at byte 2 (size)
    # Wait: the symbolic line has "0x80" in "| 0x80"! Filter out that line first!
    arr_body = m_arr.group(1)
    arr_body = re.sub(r"byte\([^)]+\)[^,]*,", "", arr_body)
    bs = [int(t, 16) for t in re.findall(r"0x[0-9A-Fa-f]+", arr_body)]

    i = 0
    payload_size, i = read_uleb(bs, i)
    payload = bs[i:]
    assert len(payload) == payload_size, f"size mismatch {len(payload)} != {payload_size}"

    p = 0
    height, p = read_uleb(payload, p)
    ranges = []
    while p < len(payload):
        first, p = read_uleb(payload, p)
        num, p = read_uleb(payload, p)
        if first == 0 and num == 0:
            break
        glyphs = []
        for cp in range(first, first + num):
            x, p = read_sleb(payload, p)
            y, p = read_sleb(payload, p)
            w, p = read_uleb(payload, p)
            gh, p = read_uleb(payload, p)
            a, p = read_uleb(payload, p)
            nbytes = (w * gh + 7) // 8
            bits = bytes(payload[p : p + nbytes])
            p += nbytes
            glyphs.append([cp, x, y, w, gh, a, bits])
        ranges.append((first, glyphs))

    tail = bytes(payload[p:])
    return font_name, height, ranges, tail


def emit_sparse_cc(font_name, source_label, height, ranges, tail):
    payload = bytearray()
    payload += write_uleb(height)
    for first, glyphs in ranges:
        payload += write_uleb(first)
        payload += write_uleb(len(glyphs))
        for cp, x, y, w, gh, a, bits in glyphs:
            payload += write_sleb(x)
            payload += write_sleb(y)
            payload += write_uleb(w)
            payload += write_uleb(gh)
            payload += write_uleb(a)
            payload += bits
    payload += write_uleb(0)
    payload += write_uleb(0)
    payload += tail

    size_bytes = write_uleb(len(payload))
    full = bytearray(size_bytes) + payload
    total_size = 2 + len(full)

    lines = [
        f"/** Font {font_name}, patched from {source_label} (DM48 hybrid) **/",
        "",
        '#include "font.h"',
        '#include "target.h"',
        '#include "object.h"',
        "",
        f"extern const unsigned char {font_name}_sparse_font_data[];",
        f"const unsigned char {font_name}_sparse_font_data[{total_size}] FONT_QSPI =",
        "{",
    ]
    row = "    byte(object::ID_sparse_font) | 0x80, byte(uint(object::ID_sparse_font) >> 7),"
    col = 2
    for b in full:
        if col % 16 == 0:
            lines.append(row)
            row = f"    0x{b:02X},"
        else:
            row += f" 0x{b:02X},"
        col += 1
    lines.append(row)
    lines.append("};")
    lines.append("")
    return "\n".join(lines)


def make_font(ttf_path, px_size, weight):
    f = ImageFont.truetype(ttf_path, px_size)
    if "SFNS" in ttf_path:                       # The STIX fallback has no axes
        f.set_variation_by_axes([weight if ax["name"] == b"Weight" else ax["default"]
                                 for ax in f.get_variation_axes()])
    return f


# ============================================================================
#
#   Grid-fitted rendering for the two large fonts
#
# ============================================================================
#
# Every glyph is stretched so its outer edges land exactly on pixel edges:
# capitals and digits fill base-cap..base, x-height letters base-xh..base, and
# round letters lose their overshoot. No edge row is ever half covered, which is
# what made letters look cut off and one row taller or shorter than each other.

S = 16  # Supersampling factor

CAPS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
MIRROR_H = set("AHIMOTUVWXYovwx8^|:.+-=_*\"'!" "ΔΘΛΞΠΦΨΩωφψθ" "ЖШДжш" "×÷±°↑↓↕↔∞¨¦•†‡"
               "\u0302\u0306\u030a\u030c\u0304")
MIRROR_V = set("CDHIOXco([{<+-=|:." "ΘΞΦθ" "ЖЭЄжэє" "×÷→←↔↕∞°•‡")
TURN = set("NZ0z%~≈" "\u0303")


class Outline:
    """A glyph rendered S times too large; coordinates are pixels from the baseline."""

    def __init__(self, font, ch, px):
        ox, oy = 2 * px * S, 2 * px * S
        im = Image.new("L", (5 * px * S, 4 * px * S), 0)
        ImageDraw.Draw(im).text((ox, oy), ch, font=font, fill=255, anchor="ls")
        x0, y0, x1, y1 = im.getbbox()
        self.x0, self.x1 = (x0 - ox) / S, (x1 - ox) / S
        self.y0, self.y1 = (y0 - oy) / S, (y1 - oy) / S
        a = np.asarray(im, dtype=np.float64)[y0:y1, x0:x1] / 255.0
        self.sum = np.pad(a, ((1, 0), (1, 0))).cumsum(0).cumsum(1)

    def sample(self, xe, ye):
        """Mean coverage of every cell between source column edges xe and row edges ye."""
        h, w = self.sum.shape
        X = np.clip((np.asarray(xe) - self.x0) * S, 0, w - 1)
        Y = np.clip((np.asarray(ye) - self.y0) * S, 0, h - 1)
        xi, yi = np.minimum(X.astype(int), w - 2), np.minimum(Y.astype(int), h - 2)
        fx, fy = X - xi, (Y - yi)[:, None]
        rows = self.sum[yi] * (1 - fy) + self.sum[yi + 1] * fy
        both = rows[:, xi] * (1 - fx) + rows[:, xi + 1] * fx
        area = np.outer(np.diff(ye), np.diff(xe)) * S * S
        return np.diff(np.diff(both, axis=0), axis=1) / area


def straight_runs(grid, max_len):
    """Lengths of ink runs that repeat unchanged on 3+ consecutive rows (= straight strokes)."""
    def runs(row):
        edges = np.flatnonzero(np.diff(np.concatenate(([0], row, [0]))))
        return {(a, b) for a, b in zip(edges[::2], edges[1::2]) if b - a <= max_len}
    rr = [runs(r) for r in grid]
    return [b - a for i in range(len(rr) - 2) for a, b in rr[i] & rr[i + 1] & rr[i + 2]]


def edge_spur(grid):
    """Shortest ink run at the left and right edges: 1 row is a stray spur on a diagonal."""
    longest = []
    for col in (grid[:, 0], grid[:, -1]):
        edges = np.flatnonzero(np.diff(np.concatenate(([0], col, [0]))))
        longest.append(max(edges[1::2] - edges[::2]))
    return min(longest)


def specks(grid):
    """Number of one-pixel nubs (ink) and notches (paper) sticking out of clean edges."""
    g = np.pad(grid, 1)
    up, down, left, right = g[:-2, 1:-1], g[2:, 1:-1], g[1:-1, :-2], g[1:-1, 2:]
    nubs = (grid == 1) & ((up + down == 0) | (left + right == 0))
    notches = (grid == 0) & ((up + down == 2) | (left + right == 2))
    return int(nubs.sum()), int(notches.sum())


def fit_glyph(outlines, ch, rows_of, stem, adv):
    """Best 1-bit rendering of ch over small weight, width and mid-line adjustments."""
    best = None
    # Ink the glyph should have: its true area, scaled by the stretch to the pixel lines
    o = outlines[0][1]
    anchors = rows_of(o)
    ink_wanted = o.sum[-1, -1] / S / S * (anchors[-1][1] - anchors[0][1]) / (o.y1 - o.y0)
    for dw, o in outlines:
        anchors = rows_of(o)                     # [(source y, target row), ...] top to bottom
        top, bottom = anchors[0][1], anchors[-1][1]
        n = bottom - top
        natural = min(o.x1 - o.x0, adv - 1)      # W and % are squeezed to fit the cell
        for w in range(max(1, int(natural) - 1), int(natural) + 3):
            if ch in MIRROR_H and (w - stem) % 2:
                continue                         # Middle stem must be centred exactly
            if w > adv - 1 or abs(w - natural) > 1.3:
                continue
            for inset, mid in itertools.product((0, 0.2, 0.4), (0, -0.25, 0.25, -0.5, 0.5)):
                xe = np.linspace(o.x0 + inset, o.x1 - inset, w + 1)
                tr = [t for _, t in anchors]
                sr = [y for y, _ in anchors]
                edges = np.arange(top, bottom + 1, dtype=float)
                if mid and ch not in MIRROR_V | TURN and n > 4:
                    t0, t1 = tr[0], tr[1]        # Slide the middle bar between fixed ends
                    m = (t0 + t1) / 2
                    ys = np.interp([t0 + (t1 - t0) * 0.15, m + mid, t1 - (t1 - t0) * 0.15], tr, sr)
                    tr = [t0, t0 + (t1 - t0) * 0.15, m, t1 - (t1 - t0) * 0.15] + tr[1:]
                    sr = [sr[0], *ys] + sr[1:]
                elif mid:
                    continue
                cover = o.sample(xe, np.interp(edges, tr, sr))
                if ch in MIRROR_H:
                    cover = (cover + cover[:, ::-1]) / 2
                if ch in MIRROR_V:
                    cover = (cover + cover[::-1]) / 2
                if ch in TURN:
                    cover = (cover + cover[::-1, ::-1]) / 2
                for thr in (0.5, 0.45, 0.55, 0.4, 0.6):
                    grid = (cover >= thr - 1e-9).astype(int)
                    if not (grid[0].any() and grid[-1].any()):
                        continue                 # Would miss its top or bottom line
                    ink = np.flatnonzero(grid.any(axis=0))
                    grid = grid[:, ink[0]:ink[-1] + 1]
                    v = straight_runs(grid, stem + 2)
                    h = straight_runs(grid.T, stem + 2)
                    score = (abs(w - natural) * 0.8 + abs(dw) * 0.01 + abs(thr - 0.5) * 4 + abs(mid) * 0.5
                             + inset * 0.5 + 25 * abs(grid.sum() / ink_wanted - 1))
                    if ch.isalnum():
                        nubs, notches = specks(grid)
                        score += 1.5 * nubs + 0.75 * notches
                        score += {1: 4, 2: 1}.get(edge_spur(grid), 0)
                    for runs, cost in ((v, 20.0), (h, 10.0)):
                        if runs:
                            score += cost * sum(abs(r - stem) for r in runs) / len(runs)
                    if best is None or score < best[0]:
                        best = score, top, grid, int(ink[0]), xe, tr, sr
    if best is None:
        raise ValueError(f"no rendering for {ch!r}")
    return best[1:]


FINE = 8                                         # Parts of a pixel when an outline is slanted


def stem_lines(grid, cover, stem):
    """Where the edges of the upright strokes are, and the pixel lines they belong on."""
    found = {}
    for y in range(len(grid)):
        edges = np.flatnonzero(np.diff(np.concatenate(([0], grid[y], [0]))))
        for a, b in zip(edges[::2].tolist(), edges[1::2].tolist()):
            if b - a <= stem + 1:
                found.setdefault((a, b), []).append(y)
    lines = {}
    for (a, b), rows in sorted(found.items(), key=lambda f: -len(f[1])):
        if len(rows) < 3 or any(abs(a - c) < 2 or abs(b - c) < 2 for c in lines):
            continue
        fine = cover[[y * FINE + i for y in rows for i in range(FINE)]]
        ink = fine[:, max(0, a - 1) * FINE:(b + 1) * FINE].sum() / len(fine) / FINE
        first = fine[:, max(0, a - 1) * FINE:(a + b) * FINE // 2].sum() / len(fine) / FINE
        lines[a], lines[b] = (a + b) / 2 - first, (a + b) / 2 - first + ink
    return sorted((x, line) for line, x in lines.items())


def slant_glyph(outlines, ch, fit, stem, flip=False):
    """The fitted glyph again, slanted as an outline: (first column, first row, grid)."""
    top, grid, skip, xe, tr, sr = fit
    rows, full = len(grid), len(xe) - 1
    if flip:                                     # The slanted form of the mirror image
        grid, skip = grid[:, ::-1], full - skip - grid.shape[1]
    upright = np.pad(grid, ((0, 0), (skip, full - skip - grid.shape[1])))
    fine_y = np.linspace(top, top + rows, rows * FINE + 1)
    fine_x = np.interp(np.arange(full * FINE + 1) / FINE, np.arange(full + 1), xe)
    above = max(stem, -top)                      # Rows over the baseline
    lean = max(1, round(above / RUN)) / above
    side = above // RUN + 3
    best = None
    for dw, o in outlines:
        cover = np.clip(o.sample(fine_x, np.interp(fine_y, tr, sr)), 0, 1)
        if ch in MIRROR_H:
            cover = (cover + cover[:, ::-1]) / 2
        if ch in MIRROR_V:
            cover = (cover + cover[::-1]) / 2
        if ch in TURN:
            cover = (cover + cover[::-1, ::-1]) / 2
        if flip:
            cover = cover[:, ::-1]
        lines = stem_lines(upright, cover, stem)
        wide = np.pad(cover, ((0, 0), (1, 0))).cumsum(1)
        for shift in (0, -0.125, 0.125, -0.25, 0.25):
            px = np.arange(-side * FINE, (full + side) * FINE + 1) / FINE
            fine = np.empty((rows * FINE, len(px) - 1))
            for y in range(rows * FINE):
                x = px - ((-top - (y + 0.5) / FINE) * lean - 0.5) - shift
                if lines:                        # Strokes start and end on pixel lines
                    src, dst = zip(*lines)
                    x = np.where(x <= dst[0], x - dst[0] + src[0],
                                 np.where(x >= dst[-1], x - dst[-1] + src[-1], np.interp(x, dst, src)))
                edge = np.interp(x * FINE, np.arange(full * FINE + 1), wide[y])
                fine[y] = np.diff(edge)
            cells = fine.reshape(rows, FINE, -1, FINE).mean(axis=(1, 3))
            new = (cells >= 0.5 - 1e-9).astype(int)
            if not (new[0].any() and new[-1].any()):
                continue
            nubs, notches = specks(new)
            score = (abs(dw) * 0.01 + abs(shift) * 4 + 25 * abs(new.sum() / grid.sum() - 1)
                     + 1.5 * nubs + 0.75 * notches + 10 * (len(parts(new)) != len(parts(grid))))
            if best is None or score < best[0]:
                best = score, new
    new = best[1]
    ink = np.flatnonzero(new.any(axis=0))
    return int(ink[0]) - side - skip, top, new[:, ink[0]:ink[-1] + 1]


def disc(w, h):
    """Filled round dot; the corner cut grows with the size."""
    cut = 1 if w < 7 else 2
    return [[int(min(c, w - 1 - c) + min(r, h - 1 - r) >= cut) for c in range(w)] for r in range(h)]


def stamp_dot(grid, top, xh, stem):
    """Replace the dot of i or j by a clean round one, centred on the stem."""
    body = grid[-xh - top:]
    left = body[len(body) // 2].index(1)
    room = left + stem + 1 - len(grid[0])
    if room > 0:                                 # The dot is wider than the stem of j
        grid = [r + [0] * room for r in grid]
        body = grid[-xh - top:]
    row = body[0]
    pad = [[0] * len(row)]
    dot = disc(stem + 2, stem + 1)
    rows = [[0] * (left - 1) + d + [0] * (len(row) - left - stem - 1) for d in dot]
    return rows + pad * (len(grid) - len(body) - len(rows)) + body


# ============================================================================
#
#   Glyph cells
#
# ============================================================================

class Cell:
    """A glyph: grid of 0/1 rows, left edge x, first row y in the line, advance."""

    def __init__(self, x, y, grid, adv):
        self.x, self.y, self.adv = x, y, adv
        self.grid = np.asarray(grid, dtype=int)
        self.h, self.w = self.grid.shape

    @classmethod
    def unpack(cls, entry):
        _, x, y, w, gh, adv, bits = entry
        return cls(x, y, np.array(unpack_grid(w, gh, bits), dtype=int).reshape(gh, w), adv)

    def entry(self):
        return [self.x, self.y, self.w, self.h, self.adv, pack_grid(self.grid.tolist())]

    def flip(self):
        return Cell(max(0, self.adv - self.x - self.w), self.y, self.grid[:, ::-1], self.adv)

    def flop(self):
        return Cell(self.x, self.y, self.grid[::-1], self.adv)

    def trim(self):
        """Same ink without the empty rows and columns around it."""
        rows, cols = np.flatnonzero(self.grid.any(axis=1)), np.flatnonzero(self.grid.any(axis=0))
        return Cell(self.x + int(cols[0]), self.y + int(rows[0]),
                    self.grid[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1], self.adv)


def merge(adv, *cells):
    """Union of cells drawn over each other."""
    x0, y0 = min(c.x for c in cells), min(c.y for c in cells)
    x1, y1 = max(c.x + c.w for c in cells), max(c.y + c.h for c in cells)
    grid = np.zeros((y1 - y0, x1 - x0), int)
    for c in cells:
        grid[c.y - y0:c.y - y0 + c.h, c.x - x0:c.x - x0 + c.w] |= c.grid
    return Cell(x0, y0, grid, adv)


def unpack_grid(w, gh, bits):
    return [
        [1 if (bits[(r * w + (w - 1 - c)) >> 3] >> ((r * w + (w - 1 - c)) & 7)) & 1 else 0
         for c in range(w)]
        for r in range(gh)
    ]


def pack_grid(grid):
    gh = len(grid)
    w = len(grid[0]) if gh else 0
    bits = bytearray((w * gh + 7) // 8)
    for r in range(gh):
        for c in range(w):
            if grid[r][c]:
                dbo = r * w + (w - 1 - c)
                bits[dbo >> 3] |= 1 << (dbo & 7)
    return bytes(bits)


def drawn(g):
    """Grid of a hand-drawn glyph."""
    return np.array([[int(c == "#") for c in row] for row in g.rows], dtype=int)


# ============================================================================
#
#   Outline jobs: everything that has to be rendered from a TTF, in parallel
#
# ============================================================================

SF_UI = "/System/Library/Fonts/SFNS.ttf"
STIX = "/System/Library/Fonts/Supplemental/STIXGeneralBolIta.otf"
ITALIC = "ⅈⅉⓧℎℓℊϖ"                    # Look like the slanted letters on the HP 48 keyboard
PLAIN = {"ℎ": "h", "ⅈ": "i", "ⅉ": "j", "ⓧ": "x", "ℊ": "g"}
_fonts, _refs, _cmaps = {}, {}, {}


def cmap(path):
    if path not in _cmaps:
        _cmaps[path] = set(TTFont(path).getBestCmap())
    return _cmaps[path]


def source_of(ttf, ch):
    """The first outline font that has ch, or None."""
    for path in ([STIX] if ch in ITALIC else [ttf, SF_UI]):
        if ord(PLAIN.get(ch, ch)) in cmap(path):
            return path
    return None


def outline(path, ch, px, weight):
    key = path, px, weight
    if key not in _fonts:
        _fonts[key] = make_font(path, px * S, weight)
    return Outline(_fonts[key], PLAIN.get(ch, ch), px)


def fit_job(job):
    """Rendering of one glyph: (key, first row from the baseline, grid, slanted forms)."""
    ttf, spec, line, base, key, ch, kind, size = job
    digit = ch in "0123456789.,:;"
    px, stem, weight = spec["px"], spec["stem"], spec["weight"]
    if digit and kind == "text":
        stem, weight = spec["digit_stem"], spec["digit_weight"]
    if kind == "small":
        px, stem, weight = spec["small_px"], spec["small_stem"], spec["small_weight"]
    path = source_of(ttf, ch)
    adv = spec["adv"] if kind != "small" else spec["small_w"] + 1
    steps = (0, -20, 20) if kind == "small" else (0, -20, 20, -40, 40, -60, 60)
    outlines = [(dw, outline(path, ch, px, weight + dw)) for dw in steps]
    if kind == "text":
        rows = text_rows(ttf, spec, ch, stem, line - base)
    else:                                        # Stretched to an exact height
        def rows(o):
            return [(o.y0, -size), (o.y1, 0)]
    fit = fit_glyph(outlines, ch, rows, stem, adv)
    leans = {}
    if kind == "text" and ord(ch) < LAST and ch.isalnum():
        leans[ch] = slant_glyph(outlines, ch, fit, stem)
        for other in "ИЯ":
            if FLIPPED[other] == ch:
                leans[other] = slant_glyph(outlines, ch, fit, stem, True)
    return key, fit[0], fit[1].tolist(), leans


def text_rows(ttf, spec, ch, stem, below):
    """Which outline heights must land on which pixel lines."""
    px, cap, asc, xh, desc = (spec[k] for k in ("px", "cap", "asc", "xh", "desc"))
    if (ttf, px) not in _refs:
        _refs[ttf, px] = {c: outline(ttf, c, px, spec["weight"]) for c in "OoxHlp+"}
    ref = _refs[ttf, px]

    def fit(o):
        y0, y1 = o.y0, o.y1
        if ch == "Q":
            return [(y0, -cap), (ref["O"].y1, 0), (y1, max(2, round(y1)))]
        if ch in CAPS:
            return [(y0, -cap), (y1, 0)]
        if ch in "acemnorsuvwxz":
            return [(y0, -xh), (y1, 0)]
        if ch in "bdhklf":
            return [(y0, -asc), (ref["o"].y0 if ch in "bdh" else ref["x"].y0, -xh), (y1, 0)]
        if ch in "gpqy":
            return [(y0, -xh), (ref["o"].y1 if ch in "pq" else 0.0, 0), (y1, desc)]
        if ch == "t":
            return [(y0, round(y0)), (ref["x"].y0, -xh), (y1, 0)]
        if ch == "i":
            return [(y0, -asc - 1), (ref["x"].y0, -xh), (y1, 0)]
        if ch == "j":
            return [(y0, -asc - 1), (ref["x"].y0, -xh), (0.0, 0), (y1, desc)]
        if ch in "!?&%":
            return [(y0, -cap), (y1, 0)]
        if ch in "-_":
            t = round((y0 + y1 - stem) / 2)
            return [(y0, t), (y1, t + stem)]
        if ch == "+":                            # As many rows as columns
            n = stem + 2 * round((y1 - y0 - stem) / 2)
            t = round((y0 + y1 - n) / 2)
            return [(y0, t), (y1, t + n)]
        if ord(ch) > 126 and unicodedata.category(ch)[0] in "LS" and ch not in MATH:
            def snap(y, *lines):                 # Overshoot of round letters
                d, t = min((abs(y - ref[r].y0 if r != "p" else y - ref[r].y1), t) for r, t in lines)
                return t if d <= px * 0.045 else round(y)
            t0 = snap(y0, ("H", -cap), ("l", -asc), ("x", -xh))
            t1 = 0 if abs(y1) <= px * 0.045 else snap(y1, ("p", desc))
            t1 = min(below, max(t0 + 1, t1))
            if t0 < 0 < t1:
                return [(y0, t0), (0.0, 0), (y1, t1)]
            return [(y0, t0), (y1, t1)]
        if ch in MATH:                           # Centred on the same line as +
            n = round(y1 - y0)
            if ch in BARRED and (n - stem) % 2:
                n += 1 if y1 - y0 > n else -1
            mid = (ref["+"].y0 + ref["+"].y1) / 2
            t = round((y0 + y1) / 2 - n / 2) if abs((y0 + y1) / 2 - mid) > 1 else round(mid - n / 2)
            return [(y0, t), (y1, t + n)]
        return [(y0, round(y0)), (y1, min(below, max(round(y0) + 1, round(y1))))]
    return fit


MATH = "×÷±≠≈≤≥∞→↔¬"
BARRED = "÷→↔"


# ============================================================================
#
#   Where every character comes from
#
# ============================================================================

def pairs(text):
    return dict(p for p in zip(text[::2], text[1::2]))


# Same shape as another character
ALIAS = pairs("ΑAΒBΕEΖZΗHΙIΚKΜMΝNΟOΡPΤTΥYΧXοoνv"
              "АAВBЕEКKМMНHОOРPСCТTХXПΠГΓЅSІIЈJаaеeоoрpсcуyхxѕsіiјj"
              "∆Δ∏Π∑Σ−-‐-⨯×ϕφℼπϹCϺM∕/₤£")
ALIAS.update({"\u00b5": "\u03bc", "\u2126": "\u03a9", "\u212b": "\u00c5", "\u00ad": "-", "\u037e": ";",
              "\u0374": "\u2032", "\u0375": ",", "\u03fb": "\u043c",
              "\u0387": "\u00b7", "\u2219": "\u00b7", "\u22c5": "\u00b7"})
SMALL_ALIAS = pairs("З3ФΦкκфφĸκ")                      # Close enough on a small grid only
FLIPPED = pairs(")(][}{><\\/»«←→≥≤ИNЯR⌐¬‛’϶ϵ›‹")   # Mirrored left to right
FLOPPED = pairs("↓↑")                                 # Mirrored top to bottom
SUPER = pairs("⁰0¹1²2³3⁴4⁵5⁶6⁷7⁸8⁹9⁻-ⁿnʳr")
SUB = pairs("₀0₁1₂2₃3₄4₅5₆6₇7₈8₉9")
FRACTIONS = {"¼": "14", "½": "12", "¾": "34", "⅛": "18", "⅜": "38", "⅝": "58", "⅞": "78"}
ROMAN = {chr(0x2160 + i): n for i, n in
         enumerate("I II III IV V VI VII VIII IX X XI XII L C D M".split())}
LIGATURES = {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl", "Ĳ": "IJ", "ĳ": "ij",
             "‼": "!!"}
BLACKBOARD = {"ℂ": "C", "ℚ": "Q", "ℝ": "R"}
SPACING = {"´": "\u0301", "¨": "\u0308", "¸": "\u0327", "ˆ": "\u0302", "ˇ": "\u030c", "˘": "\u0306",
           "˙": "\u0307", "˚": "\u030a", "˛": "\u0328", "˜": "\u0303", "˝": "\u030b",
           "ˉ": "\u0304", "\u0384": "tonos", "\u0385": "\u0344"}
DOTS = "\u0307\u0308\u0323\u0344"
BELOW = "\u0323\u0326\u0327\u0328"
SPACES = "\u2002\u2003\u2004\u2005\u2006\u205f"
# FogSans pictograms that stay: astronomy, zodiac, chess, music, the menu badges
KEEP = set("ⒸⒹⒺⓁⓅⓇⓈⓋ◢◣◤◥◘◙★☼☽☾♂♃♄♅♆♇⚙⛢℡℅℮‽ˀ₧\uf6c3\uf00a") | {
    chr(c) for c in range(0x2648, 0x2670)}


class Font:
    """Builds every glyph of one screen font."""

    def __init__(self, name, spec, line, base, old):
        self.name, self.spec, self.line, self.base = name, spec, line, base
        self.old = old                           # codepoint -> FogSans entry
        self.small = "glyphs" in spec
        self.adv, self.cap, self.xh, self.s = (spec[k] for k in ("adv", "cap", "xh", "stroke"))
        self.w, self.t = spec["cell"], spec["thin"]
        self.cap_y = base - self.cap
        self.gap = spec["gap"]
        self.alias = {**ALIAS, **SMALL_ALIAS} if self.small else ALIAS
        self.cells, self.fits, self.leans, self.origin = {}, {}, {}, {}

    # ---- Outline renderings ------------------------------------------------

    def jobs(self, ttf, chars):
        """Renderings the font needs: text, exponent digits and accents."""
        def job(key, ch, kind="text", size=0):
            return ttf, self.spec, self.line, self.base, key, ch, kind, size
        out = [job(c, c) for c in chars if self.wants_outline(ttf, c)]
        if not self.small:
            out += [job(("small", c), c, "small", self.spec["small_h"]) for c in "0123456789"]
            out += [job(("small", c), c, "small", self.spec["small_xh"]) for c in "nrx"]
            out += [job(("root", "3"), "3", "small", self.spec["root_h"])]
            for mark, (ch, h) in self.spec["marks"].items():
                out += [job(("mark", mark, n), ch, "mark", n) for n in {h, self.spec["stacked"]}]
        return out

    def wants_outline(self, ttf, c):
        if c in self.spec["glyphs" if self.small else "drawn"]:
            return False
        if ord(c) > 126:
            if (c in self.alias or c in FLIPPED or c in FLOPPED or c in SUPER or c in SUB or c in FRACTIONS
                    or c in ROMAN or c in LIGATURES or c in BLACKBOARD or c in SPACING or c in SHAPES
                    or c in BOXED or c in KEEP or c in SPACES or c in "\u00a0\u2007⁄⁳∛∜↨–—―¯‾‗…•·°ıȷŉŀĿℏϵ⌂"
                    or unicodedata.combining(c) or c.isalpha() and len(unicodedata.normalize("NFD", c)) > 1):
                return False
            if self.small and c in BARS:
                return False
        elif c in " " or c in FLIPPED:
            return False
        return source_of(ttf, c) is not None

    # ---- Cells -------------------------------------------------------------

    def centred(self, grid, top, adv=None):
        """Cell for a grid whose first row is top, counted from the capitals."""
        grid = np.asarray(grid)
        w = grid.shape[1]
        adv = adv or max(self.adv, w + 2 if w > self.adv else 0)
        return Cell((adv - w) // 2, self.cap_y + top, grid, adv)

    def get(self, c):
        if c not in self.cells:
            cell = None if c in KEEP or self.small and c == "№" else self.build(c)
            self.origin[c] = "drawn" if cell else "FogSans"
            self.cells[c] = cell or Cell.unpack(self.old[ord(c)])
        return self.cells[c]

    def build(self, c):
        """New cell for c, or None to keep the FogSans one."""
        old = Cell.unpack(self.old[ord(c)]) if ord(c) in self.old else None
        if c in " \u00a0":                       # A narrower space keeps 3-digit groups together
            return Cell(0, self.base - 1, [[0]], round(self.adv * 0.55))
        if c == "\u2007":
            return Cell(0, self.base - 1, [[0]], self.adv)
        if self.small and c in self.spec["glyphs"]:
            g = self.spec["glyphs"][c]
            grid = drawn(g)
            if c.isalnum() and ord(c) < 127:     # Narrow letters keep the common left edge
                return Cell((self.adv - self.w) // 2, self.cap_y + g.top, grid, self.adv)
            return self.centred(grid, g.top)
        if not self.small and c in self.spec["drawn"]:
            g = self.spec["drawn"][c]
            return self.centred(drawn(g), g.top)
        if c in self.alias:
            return self.copy(self.alias[c])
        if c in FLIPPED:
            return self.get(FLIPPED[c]).flip()
        if c in FLOPPED:
            return self.get(FLOPPED[c]).flop()
        if c in SHAPES:
            top, grid, *adv = SHAPES[c](self)
            return self.centred(grid, top, *adv)
        if c in BOXED:
            return Cell(old.x, old.y, boxed(c, old.w, old.h, self), old.adv)
        for special in (self.bars, self.digits, self.roots, self.sequences, self.accents, self.dots):
            cell = special(c, old)
            if cell is not None:
                return cell
        if c in self.fits:
            top, grid = self.fits[c]
            return self.centred(self.polish(c, top, grid), self.polish_top(c, top) + self.cap)
        return None

    def copy(self, c):
        o = self.get(c)
        return Cell(o.x, o.y, o.grid, o.adv)

    # ---- Clean dots on the outline glyphs -----------------------------------

    def polish(self, c, top, grid):
        if self.small:
            return grid
        if c == ".":
            d = self.dot_size()
            return disc(d, d)
        if c == ":":
            d = self.s + 2
            return disc(d, d) + [[0] * d] * (self.xh - 2 * d) + disc(d, d)
        if c in "ij":
            return stamp_dot(grid, top, self.xh, self.s)
        return grid

    def polish_top(self, c, top):
        if self.small:
            return top
        return {".": -self.dot_size(), ":": -self.xh}.get(c, top)

    def dot_size(self):
        return self.spec["digit_stem"] + 2 + (self.adv - self.spec["digit_stem"]) % 2

    # ---- Bars and dots -----------------------------------------------------

    def axis(self):
        """Middle of the plus sign, in half rows from the top of the line."""
        plus = self.get("+")
        return 2 * plus.y + plus.h

    def bars(self, c, old):
        minus = self.get("-") if c in "–—―¯‾‗↨" else None
        if c in "–—―":
            adv = self.adv if c == "–" else round(self.adv * 1.5)
            return Cell(1, minus.y, np.ones((minus.h, adv - 2), int), adv)
        if c in "¯‾":
            return Cell(1, self.cap_y, np.ones((minus.h, self.adv - 2), int), self.adv)
        if c == "‗":
            t = max(1, self.s - 1)
            grid = np.ones((3 * t, self.adv - 2), int)
            grid[t:2 * t] = 0
            return Cell(1, min(self.base + 1, self.line - 3 * t), grid, self.adv)
        if c == "↨":
            arrow = self.get("↕")
            bar = Cell(arrow.x, min(arrow.y + arrow.h + 1, self.line - self.s),
                       np.ones((self.s, arrow.w), int), arrow.adv)
            return merge(arrow.adv, arrow, bar)
        if c in BARS and self.small:
            return self.crossed(c)
        if c == "ℏ":
            h = self.get("ℎ").trim()
            t = max(1, self.s - 1)
            row = max(1, round(self.cap * 0.12))
            left = int(np.flatnonzero(h.grid[row])[0])
            bar = Cell(h.x + left - self.s, h.y + row, np.ones((t, 3 * self.s), int), h.adv)
            return merge(h.adv, h, bar)
        return None

    def crossed(self, c):
        """Letters with a bar through a stem."""
        base, where = BARS[c]
        o = self.get(base).trim()
        s = self.s
        upper = o.y + max(1, (self.cap - self.xh - s) // 2)
        if where == "stem":                      # Through the left stem, at half height
            return merge(o.adv, o, Cell(o.x - 1, o.y + self.cap // 2 - s // 2, np.ones((s, 2 * s + 1), int), 0))
        if where == "wide":                      # Through both stems, high up
            return merge(o.adv + 1, o, Cell(o.x - 1, o.y + s, np.ones((s, o.w + 2), int), 0))
        if where == "mid":                       # Through a middle stem
            n = 3 * s
            y = o.y + (o.h - s + 1) // 2 + (1 if base == "t" else 0)
            stem = np.flatnonzero(o.grid[y - o.y])
            x = o.x + (int(stem[0]) + int(stem[-1]) + 1 - n) // 2
            return merge(o.adv, o, Cell(x, y, np.ones((s, n), int), 0))
        t = max(1, self.cap - self.xh - 2)       # Through an ascender, clear of the bowl
        x = o.x - 1 if where == "left" else o.x + o.w - 2 * s
        t = min(t, s)
        return merge(o.adv, o, Cell(x, min(upper, o.y + 1), np.ones((t, 2 * s + 1), int), 0))

    def dots(self, c, old):
        if c in "·•" and not self.small:
            d = self.s + 2 if c == "·" else round(self.adv * 0.4)
            d += (d - self.get("+").h) % 2       # Centred on the plus sign
            return Cell((self.adv - d) // 2, (self.axis() - d) // 2, circle(d, d), self.adv)
        if c == "°" and not self.small:
            d = round(self.adv * 0.56)
            return self.centred(circle(d, d, self.s), 0)
        if c == "…" and not self.small:
            d = (self.adv - 3) // 4
            gap = (self.adv - 1 - 3 * d) // 2
            one, space = np.array(disc(d, d)), np.zeros((d, gap), int)
            return self.centred(np.hstack([one, space, one, space, one]), self.cap - d)
        if c == "ϵ":
            o = self.get("c")
            grid = o.grid.copy()
            y = (o.h - self.s) // 2
            grid[y:y + self.s, self.s:o.w - self.s] = 1
            return Cell(o.x, o.y, grid, o.adv)
        if c == "⌂":
            w = self.adv - 4 + self.adv % 2
            h = self.cap - 2
            grid = np.zeros((h, w), int)
            for r in range(h):
                k = max(0, w // 2 - r) if r < w // 2 else 0
                grid[r, k:w - k] = 1
            s = self.s
            inner = np.zeros_like(grid)
            for r in range(s + 1, h - s):
                k = max(s, w // 2 - r + s + s // 2)
                inner[r, k:w - k] = 1
            return self.centred(grid - (grid & inner), 2)
        return None

    # ---- Exponents, indices and fractions ----------------------------------

    def small_digit(self, d):
        if d == "-":
            return np.ones((self.spec["small_stem"], self.spec["small_w"] - 1), int)
        if self.small:
            return drawn(self.spec["small"][d])
        return np.asarray(self.fits["small", d][1])

    def digits(self, c, old):
        gap = self.spec["small_gap"]
        w = self.spec["small_w"]
        if c in SUPER or c in SUB:
            d = (SUPER.get(c) or SUB.get(c))
            grid = self.small_digit(d)
            bottom = (self.old[ord("²")][2] if c in SUPER else self.old[ord("₂")][2]) + self.spec["small_h"]
            y = bottom - len(grid)
            if d == "-":
                y = bottom - (self.spec["small_h"] + len(grid)) // 2
            if d.isdigit():                      # Digits share one width so columns line up
                pad = w - grid.shape[1]
                return Cell(1 + pad // 2, y, grid, w + gap)
            return Cell(1, y, grid, grid.shape[1] + gap)
        if c == "⁄":
            h, n = old.h, old.w
            grid = np.zeros((h, n), int)
            t = self.spec["small_stem"]
            for r in range((h + 1) // 2):
                x = round((n - t) * (h - 1 - r) / (h - 1))
                grid[r, x:x + t] = 1
                grid[h - 1 - r, n - x - t:n - x] = 1
            low = self.old[ord("₀")][2] - old.y  # The index starts right of the bar
            return Cell(old.x, old.y, grid, int(np.flatnonzero(grid[low])[-1]) + 1)
        if c in FRACTIONS:
            up, low = FRACTIONS[c]
            top, bar, bottom = self.get({v: k for k, v in SUPER.items()}[up]), self.get("⁄"), \
                self.get({v: k for k, v in SUB.items()}[low])
            x = top.adv - (gap - 1)
            a = Cell(top.x - 1, top.y, top.grid, 0)
            b = Cell(x, bar.y, bar.grid, 0)
            d = Cell(x + bar.adv + bottom.x, bottom.y, bottom.grid, 0)
            cell = merge(0, a, b, d)
            cell.x, cell.adv = 1, cell.w + 2
            return cell
        if c == "⁳":                             # The "times ten to the" of numbers
            one, zero = self.small_digit("1"), self.small_digit("0")
            times = self.small_times()
            parts, x = [], 1
            for k, g in enumerate((times, one, zero)):
                y = self.base - len(g) - (1 if k == 0 else 0)
                parts.append(Cell(x, y, g, 0))
                x += g.shape[1] + (gap - 1 if k else gap)
            return merge(x + 1, *parts)
        return None

    def small_times(self):
        """A small multiplication sign, 45 degrees and turn symmetric."""
        t = self.spec["small_stem"]
        n = self.spec["times"]
        grid = np.zeros((n, n), int)
        for r in range(n):
            for c in range(n):
                if t < 3:                        # Two pixels wide: steps of one
                    r1, c1 = min(r, n - 1 - r), min(c, n - 1 - c)
                    grid[r, c] = r1 <= c1 <= r1 + 1
                else:
                    grid[r, c] = min(abs(r - c), abs(r + c - n + 1)) < (t + 1) / 2
        return grid

    def roots(self, c, old):
        if c not in "∛∜":
            return None
        root = self.get("√").trim()
        if c == "∛":
            index = drawn(self.spec["small"]["root3"]) if self.small else np.asarray(self.fits["root", "3"][1])
        else:                                    # DB48X shows the x-th root with this one
            index = drawn(self.spec["small"]["rootx"]) if self.small else np.asarray(self.fits["small", "x"][1])
        num = Cell(0, root.y, index, 0)
        halo = np.pad(index, 1)
        for d in ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (-1, -1), (1, -1), (-1, 1)):
            halo |= np.roll(np.pad(index, 1), d, (0, 1))
        for x in range(-root.w, index.shape[1] + 2):
            both = np.zeros((self.line + 4, 3 * self.adv), int)
            both[num.y + 1:num.y + 1 + halo.shape[0], self.adv - 1:self.adv - 1 + halo.shape[1]] += halo
            both[root.y + 2:root.y + 2 + root.h, self.adv + x:self.adv + x + root.w] += root.grid
            if both.max() < 2 and x >= 0:
                break
        cell = merge(0, num, Cell(x, root.y, root.grid, 0))
        cell.x, cell.adv = 0, max(self.adv, cell.w + 1)
        return cell

    # ---- Several letters in one glyph --------------------------------------

    def sequences(self, c, old):
        if c in LIGATURES:
            cells, x = [], 0
            for k in LIGATURES[c]:
                o = self.get(k)
                cells.append(Cell(x + o.x, o.y, o.grid, 0))
                x += o.adv
            return merge(x, *cells)
        if c in ROMAN:
            bar = np.ones((self.cap, self.s), int)
            parts, x = [], 1
            for k in ROMAN[c]:
                g = bar if k == "I" else self.get(k).trim().grid
                parts.append(Cell(x, self.cap_y, g, 0))
                x += g.shape[1] + self.s
            return merge(x + 1 - self.s + 1, *parts)
        if c in BLACKBOARD:                      # A thin line inside the left stroke
            o = self.get(BLACKBOARD[c]).trim()
            grid = o.grid.copy()
            t = max(1, self.s - 1)
            x = self.s + max(1, self.s - 1)
            grid[1:self.cap - 1, x:x + max(1, t - (self.s > 3))] = 1
            return Cell(o.x, o.y, grid, o.adv)
        if c == "ŉ":
            quote, n = self.get("’").trim(), self.get("n").trim()
            return merge(quote.w + n.w + 3, Cell(0, quote.y, quote.grid, 0),
                         Cell(quote.w + 1, n.y, n.grid, 0))
        if c in "Ŀŀ":
            o = self.get("L" if c == "Ŀ" else "l").trim()
            d = self.s
            right = o.x + int(np.flatnonzero(o.grid[o.h // 2])[-1]) + 1
            dot = Cell(right + self.s, o.y + o.h // 2 - d // 2, np.ones((d, d), int), 0)
            return merge(max(o.adv, dot.x + d + 1), o, dot)
        return None

    # ---- Accents -----------------------------------------------------------

    def mark(self, m, stacked):
        """Grid of an accent; stacked accents are flatter."""
        if self.small:
            grid = drawn(self.spec["mark_glyphs"][m])
            keep = self.spec["stacked"]
            if stacked and len(grid) > keep:
                grid = np.vstack([grid[:keep - 1], grid[-1:]])
            return grid
        s = self.s
        h = self.spec["stacked"] if stacked else s + 1
        if m in "\u0307\u0323":
            return np.array(disc(s + 2, s + 1))
        one, space = np.array(disc(s + 1, h)), np.zeros((h, s + 1), int)
        if m == "\u0308":
            return np.hstack([one, space, one])
        if m == "tonos":
            return np.ones((self.spec["marks"]["\u0301"][1], s), int)
        if m == "\u0344":
            n = self.spec["marks"]["\u0301"][1]
            low = np.vstack([np.zeros((n - h, s + 1), int), one])
            thin = np.zeros((n, max(1, s - 2)), int)
            return np.hstack([low, thin, np.ones((n, s), int), thin, low])
        ch, h = self.spec["marks"][m]
        return np.asarray(self.fits["mark", m, self.spec["stacked"] if stacked else h][1])

    def dotless(self, c):
        o = self.get(c)
        cut = self.base - self.xh - o.y
        return Cell(o.x, o.y + cut, o.grid[cut:], o.adv)

    def accents(self, c, old):
        if c in "ıȷ":
            return self.dotless("i" if c == "ı" else "j")
        if c in SPACING or unicodedata.combining(c):
            m = SPACING.get(c, c)
            cell = self.put(None, m, self.adv // 2, self.base - self.xh, False)
            cell.adv = self.adv
            if unicodedata.combining(c):         # Drawn over the letter before it
                cell.x, cell.adv = cell.x - self.adv, 0
            return cell
        parts = unicodedata.normalize("NFD", c)
        if len(parts) < 2 or not c.isalpha():
            return None
        letter, marks = parts[0], list(parts[1:])
        greek = "GREEK" in unicodedata.name(c)
        if greek and marks == ["\u0301"] and letter.isupper():
            o, tonos = self.get(letter), self.mark("tonos", False)
            n = tonos.shape[1] + 1
            return merge(o.adv + n, Cell(0, self.cap_y, tonos, 0), Cell(o.x + n, o.y, o.grid, 0))
        if greek and marks == ["\u0308", "\u0301"]:
            marks = ["\u0344"]
        elif greek:
            marks = ["tonos" if m == "\u0301" else m for m in marks]
        if letter in "GKLNRgklnr":               # Latvian: a comma, above the g
            marks = [{"g": "\u0312"}.get(letter, "\u0326") if m == "\u0327" else m for m in marks]
        if letter in "dltL" and "\u030c" in marks:
            marks = ["\u0315"]
        above = [m for m in marks if m not in BELOW and m not in "\u031b\u0315"]
        if letter in "ij" and above:
            o = self.dotless(letter)
        elif letter == "і" and above:            # Cyrillic
            o = self.dotless("i")
        else:
            o = self.get(letter)
        o = o.trim()
        body = o
        ink = np.flatnonzero(o.grid[0]) if letter in "ijlLі" else np.array([0, o.w - 1])
        mid2 = 2 * o.x + int(ink[0]) + int(ink[-1]) + 1
        top = o.y
        order = sorted(marks, key=lambda m: m in "\u0301\u0300\u0303\u0309")
        for m in order:
            if m == "\u0315":
                g = self.mark(m, False)
                right = o.x + int(np.flatnonzero(o.grid[:max(1, o.h // 3)].any(axis=0))[-1]) + 1
                x = right + max(1, self.s - 2)
                body = merge(max(o.adv, x + g.shape[1]), body, Cell(x, o.y, g, 0))
            elif m == "\u031b":
                g = self.mark(m, False)
                x = o.x + o.w - 1
                body = merge(max(o.adv, x + g.shape[1] + 1), body,
                             Cell(x, max(0, o.y - len(g) // 2), g, 0))
            elif m in BELOW:
                x2 = mid2
                if m == "\u0328":
                    x2 = None
                body = merge(body.adv, body, self.put(o, m, x2, None, False))
            else:
                stacked = len(above) > 1
                cell = self.put(o, m, mid2, top, stacked)
                body = merge(body.adv, body, cell)
                top = cell.y
        body.adv = max(body.adv, body.x + body.w)
        if body.x < 0:
            body.adv, body.x = body.adv - body.x, 0
        return body

    def put(self, o, m, mid2, top, stacked):
        """Cell of accent m; mid2 is twice the centre column it hangs over."""
        g = self.mark(m, stacked)
        h, w = g.shape
        if o is None:
            mid2, bottom = 2 * mid2, self.base
        else:
            bottom = o.y + o.h
        if m == "\u0328":                        # The ogonek grows out of the right foot
            foot = int(np.flatnonzero(o.grid[-1])[-1]) + o.x if o else self.adv // 2
            x = min(foot - int(np.flatnonzero(g[0])[-1]), (o.adv if o else self.adv) - w)
            return Cell(x, bottom, g, 0)
        x = (mid2 - w) // 2
        if m == "\u0327":
            return Cell(x, bottom, g, 0)
        if m in BELOW:
            y = min(self.base + self.gap, self.line - h)
            if o is not None and o.y + o.h > self.base:
                x = o.x + o.w - w + 1            # Beside the tail of y
            return Cell(x, y, g, 0)
        gap = 1 if stacked else self.gap
        return Cell(x, max(0, top - gap - h), g, 0)


BARS = {"Đ": ("D", "stem"), "Ð": ("D", "stem"), "đ": ("d", "right"), "Ħ": ("H", "wide"),
        "ħ": ("h", "left"), "Ŧ": ("T", "mid"), "ŧ": ("t", "mid")}


# ============================================================================
#
#   Checks and output
#
# ============================================================================

def check_font(name, glyphs, baseline, spec):
    """Fail the patch if a height or a symmetry rule is broken."""
    def grid(ch):
        return glyphs[ch].grid.tolist()

    cap, xh = spec["cap"], spec["xh"]
    for ch in CAPS:
        g = glyphs[ch]
        assert g.y == baseline - cap, f"{name}: {ch!r} top is off the capital line"
        assert ch == "Q" or g.y + g.h == baseline, f"{name}: {ch!r} bottom is off the baseline"
    for ch in "acemnorsuvwxz":
        g = glyphs[ch]
        assert (g.y, g.y + g.h) == (baseline - xh, baseline), f"{name}: {ch!r} is off the x-height"
    for ch in "AHIMOTUVWXYovwx8ΔΛΠΦΨΩШ×÷±↑↓↕↔∞":
        assert all(r == r[::-1] for r in grid(ch)), f"{name}: {ch!r} is not left-right symmetric"
    for ch in "CDHIOXco×÷→←↔" + ("BEK38" if "glyphs" in spec else ""):
        assert grid(ch) == grid(ch)[::-1], f"{name}: {ch!r} is not top-bottom symmetric"
    for ch in "NZz0":
        assert grid(ch) == [r[::-1] for r in grid(ch)[::-1]], f"{name}: {ch!r} is not turn symmetric"
    for ch in map(chr, range(0x21, 0x7F)):
        assert glyphs[ch].adv == spec["adv"], f"{name}: {ch!r} breaks the fixed advance"
    # One stroke width for all fitted digits of a size, also the round ones
    fitted = () if "glyphs" in spec else (("0123456789", spec["digit_stem"]),
                                          ("⁰¹²³⁴⁵⁶⁷⁸⁹", spec["small_stem"]))
    for digits, stem in fitted:
        for ch in digits:
            # Rows cut the strokes: long runs are bars, slanted parts measure one more
            runs = [len(run) for r in grid(ch) for run in "".join(".#"[v] for v in r).split(".") if run]
            widths = sorted(n for n in runs if n <= 2 * stem)
            middle = widths[len(widths) // 2]
            assert stem <= middle <= stem + 1, f"{name}: {ch!r} strokes are {middle} px, not {stem}"
    # A letter keeps its height whatever is put on it
    for ch in POLISH:
        letter = {"ł": "l", "Ł": "L"}.get(ch) or unicodedata.normalize("NFD", ch)[0]
        a, b = glyphs[letter], glyphs[ch]
        assert b.y <= a.y and b.y + b.h >= a.y + a.h, f"{name}: {ch!r} is cut"
        assert b.adv == a.adv, f"{name}: {ch!r} is not as wide as {letter!r}"


def slanted_ranges(name, font):
    """Slanted letters and digits as ranges of consecutive characters."""
    spec, ranges = font.spec, []
    for cp in sorted(cp for cp in font.old if 32 < cp < LAST and chr(cp).isalnum()):
        x, y, grid = slanted(name, chr(cp), font.get, font.base, spec["stroke"], spec["xh"], font.alias,
                             font.leans)
        assert y >= 0 and y + len(grid) <= font.line, f"{name}: slanted {chr(cp)!r} leaves the line"
        assert len(parts(grid)) <= len(parts(font.get(chr(cp)).grid)), f"{name}: slanted {chr(cp)!r} falls apart"
        entry = [OFFSET + cp] + Cell(x, y, grid, font.get(chr(cp)).adv).entry()
        if ranges and ranges[-1][1][-1][0] == OFFSET + cp - 1:
            ranges[-1][1].append(entry)
        else:
            ranges.append((OFFSET + cp, [entry]))
        if chr(cp) in "AHKMNVWvw":               # A straight side only ever steps one way
            left = [int(np.flatnonzero(r)[0]) for r in grid]
            assert left in (sorted(left), sorted(left)[::-1]), f"{name}: slanted {chr(cp)!r} is wavy"
    return ranges


POLISH = "ąćęłńóśźżĄĆĘŁŃÓŚŹŻ"

LARGE_MARKS = {"\u0300": "\u0300", "\u0301": "\u0301", "\u0302": "\u0302", "\u0303": "\u0303",
               "\u0304": "\u0304", "\u0306": "\u0306", "\u0309": "\u0309", "\u030a": "\u030a",
               "\u030b": "\u030b", "\u030c": "\u030c", "\u0312": "‘", "\u0315": "’",
               "\u031b": "\u031b", "\u0326": ",", "\u0327": "\u0327", "\u0328": "\u0328"}


def mark_heights(default, **other):
    return {m: (ch, other.get(f"u{ord(m):04x}", default)) for m, ch in LARGE_MARKS.items()}


# weight must give strokes of about stem pixels at px, or round letters come out
# thinner than straight ones: their strokes have no straight run to pull on.
SPECS = {
    "HelpFont":    dict(glyphs=HELP, mark_glyphs=HELP_MARKS, small=HELP_SMALL,
                        cell=8, adv=10, cap=12, asc=12, xh=9, desc=3, stroke=2, thin=1, gap=1,
                        px=16, weight=560, stem=2, digit_weight=560, digit_stem=2,
                        small_h=8, small_w=6, small_stem=2, small_gap=2, stacked=2, times=6),
    "ReducedFont": dict(glyphs=REDUCED, mark_glyphs=REDUCED_MARKS, small=REDUCED_SMALL,
                        cell=10, adv=14, cap=16, asc=16, xh=12, desc=4, stroke=2, thin=2, gap=1,
                        px=22, weight=460, stem=2, digit_weight=460, digit_stem=2,
                        small_h=11, small_w=7, small_stem=2, small_gap=2, stacked=2, times=8),
    "StackFont":   dict(drawn=STACK, px=30, cell=15, adv=19, cap=21, asc=22, xh=16, desc=6, stroke=3, thin=2, gap=2,
                        weight=490, stem=3, digit_weight=490, digit_stem=3,
                        small_h=14, small_xh=10, small_w=9, small_stem=3, small_px=20, small_weight=760,
                        small_gap=2, root_h=10, stacked=3, times=10,
                        marks=mark_heights(5, u0304=3, u0303=4, u0315=7, u031b=6, u0326=5, u0327=6,
                                           u0328=6)),
    "EditorFont":  dict(drawn=EDITOR, px=44, cell=21, adv=27, cap=32, asc=33, xh=24, desc=8, stroke=4, thin=3, gap=3,
                        weight=420, stem=4, digit_weight=420, digit_stem=4,
                        small_h=21, small_xh=15, small_w=13, small_stem=4, small_px=30, small_weight=670,
                        small_gap=3, root_h=15, stacked=5, times=14,
                        marks=mark_heights(8, u0304=4, u0303=6, u0306=7, u0315=11, u031b=9, u0326=6,
                                           u0327=8, u0328=8)),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ttf", default="/System/Library/Fonts/SFNSMono.ttf")
    ap.add_argument("--fonts", default=",".join(SPECS))
    args = ap.parse_args()

    loaded = {}
    for name in args.fonts.split(","):
        text = subprocess.check_output(["git", "-C", ROOT, "show", f"upstream/stable:fonts/{name}.cc"],
                                       text=True)
        font_name, line, ranges, tail = parse_sparse_cc(text)
        old = {g[0]: list(g) for _, glyphs in ranges for g in glyphs}
        base = old[ord("0")][2] + old[ord("0")][4]
        loaded[name] = Font(font_name, SPECS[name], line, base, old), ranges, tail

    with multiprocessing.Pool() as pool:
        for name, (font, _, _) in loaded.items():
            chars = [chr(cp) for cp in font.old if cp > 32]
            font.pending = pool.imap_unordered(fit_job, font.jobs(args.ttf, chars), 4)
        for name, (font, ranges, tail) in loaded.items():
            for key, top, grid, leans in font.pending:
                font.fits[key] = top, grid
                font.leans.update(leans)
            for cp in font.old:
                if cp >= 32:
                    c = font.get(chr(cp))
                    assert c.y >= 0 or cp > 0x2300 or chr(cp) in KEEP, f"{name}: {chr(cp)!r} above the line"
                    assert c.y + c.h <= font.line or cp > 0x2300, f"{name}: {chr(cp)!r} below the line"
            check_font(name, font.cells, font.base, font.spec)
            for _, glyphs in ranges:
                for g in glyphs:
                    if g[0] >= 32:
                        g[1:] = font.cells[chr(g[0])].entry()
            ranges = sorted(ranges + slanted_ranges(name, font), key=lambda r: r[0])
            source = "hand-drawn DM48 glyphs" if font.small else os.path.basename(args.ttf)
            with open(os.path.join(ROOT, "fonts", name + ".cc"), "w") as f:
                f.write(emit_sparse_cc(font.name, source, font.line, ranges, tail))
            kept = "".join(c for c, o in font.origin.items() if o == "FogSans" and c not in KEEP)
            print(f"{name:11s}: line {font.line} baseline {font.base} capitals {font.cap} x-height {font.xh} "
                  f"advance {font.adv} from {source}; outlines {len(font.fits)}, "
                  f"unexpected FogSans: {kept or 'none'}", flush=True)


if __name__ == "__main__":
    main()
