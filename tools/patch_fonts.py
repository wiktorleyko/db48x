#!/usr/bin/env python3
"""Patch ASCII (+ core math) glyphs of DB48X sparse_font .cc files from a TTF/OTF.

Preserves all non-patched Unicode math/engineering glyphs from the original FogSans
font as seamless fallback, and aligns every replacement glyph to the exact original
baseline so mixed formulas (e.g. 2*pi + sqrt(x)) align cleanly.
"""
import argparse
import os
import re
import subprocess
from PIL import Image, ImageDraw, ImageFont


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


def make_font(ttf_path, px_size, weight=None):
    f = ImageFont.truetype(ttf_path, px_size)
    if weight is not None:
        try:
            axes = f.get_variation_axes()
            vals = []
            for ax in axes:
                if ax["name"] == b"Weight":
                    vals.append(weight)
                else:
                    vals.append(ax["default"])
            f.set_variation_by_axes(vals)
        except Exception:
            pass
    return f


def _measure_stems(grid, max_w):
    """Return horizontal black run widths across the middle 60% of rows (excluding wide bars)."""
    gh = len(grid)
    if gh < 4:
        return []
    runs = []
    r0 = max(1, int(gh * 0.2))
    r1 = max(r0 + 1, int(gh * 0.8))
    for r in range(r0, r1):
        cur = 0
        for v in grid[r]:
            if v:
                cur += 1
            elif cur:
                if cur <= max_w:
                    runs.append(cur)
                cur = 0
        if cur and cur <= max_w:
            runs.append(cur)
    return runs


def _stem_asymmetry(grid, max_w):
    """Average |left_stem - right_stem| across middle rows that have exactly 2 stems."""
    gh = len(grid)
    if gh < 5:
        return 0.0
    r0 = max(1, int(gh * 0.25))
    r1 = max(r0 + 1, int(gh * 0.75))
    tot = 0.0
    cnt = 0
    for r in range(r0, r1):
        rr = []
        cur = 0
        for v in grid[r]:
            if v:
                cur += 1
            elif cur:
                rr.append(cur)
                cur = 0
        if cur:
            rr.append(cur)
        if len(rr) == 2 and max(rr) <= max_w:
            tot += abs(rr[0] - rr[1])
            cnt += 1
    return tot / cnt if cnt else 0.0


def render_glyph(font, ch, target_baseline, font_height, fixed_adv, threshold=136,
                 center_x=False, sym_h=False, sym_v=False, font_4x=None, target_stem=None):
    """Render a single 1-bit monochrome glyph in DB48X mirrored-X sparse bit packing.

    When ``font_4x`` and ``target_stem`` are provided, sweeps 4x subpixel X phases
    and gentle threshold adjustments to snap every vertical stem uniformly to
    ``target_stem`` pixels (preventing e.g. 3px 'H'/'d'/'n' stems beside 2px letters)
    and enforces symmetry via exact half-mirroring without grayscale-blend bloating.
    """
    if ch == " ":
        return 0, max(0, target_baseline - 1), 1, 1, fixed_adv, b"\x00"

    if font_4x is not None and target_stem is not None and (ch.isalnum() or ch in "?!#$%&@"):
        S = 4
        cw = max(80, fixed_adv * 4) * S
        ch_box = max(80, font_height * 3) * S
        ox = (cw // 3) // S * S
        oy = (ch_box // 2) // S * S

        big = Image.new("L", (cw, ch_box), 0)
        ImageDraw.Draw(big).text((ox, oy), ch, font=font_4x, fill=255, anchor="ls")
        if not big.getbbox():
            return 0, max(0, target_baseline - 1), 1, 1, fixed_adv, b"\x00"

        # Reference vertical bounds at neutral phase & threshold to keep baseline/cap height steady
        ref_small = big.resize((cw // S, ch_box // S), Image.Resampling.BOX)
        ref_bb = ref_small.point(lambda p: 255 if p >= threshold else 0, mode="1").getbbox()
        ref_h = (ref_bb[3] - ref_bb[1]) if ref_bb else None

        best = None
        max_w = target_stem + 2
        for dt in (0, -8, 8, -16, 16, -24, 24, -32, 32):
            thr = max(48, min(224, threshold + dt))
            for dx in range(S):
                shifted = Image.new("L", (cw, ch_box), 0)
                shifted.paste(big, (dx, 0))
                small = shifted.resize((cw // S, ch_box // S), Image.Resampling.BOX)
                b1 = small.point(lambda p: 255 if p >= thr else 0, mode="1")
                sbb = b1.getbbox()
                if not sbb:
                    continue
                x0, y0, x1, y1 = sbb
                w = x1 - x0
                gh = y1 - y0
                px = b1.load()
                grid = [[1 if px[x0 + c, y0 + r] else 0 for c in range(w)] for r in range(gh)]
                if sym_h and w > 1:
                    for r in range(gh):
                        for c in range(w // 2):
                            grid[r][w - 1 - c] = grid[r][c]
                if sym_v and gh > 1:
                    for r in range(gh // 2):
                        grid[gh - 1 - r] = grid[r][:]

                runs = _measure_stems(grid, max_w)
                if not runs:
                    continue
                # Heavy penalty for any stem differing from target_stem, plus left-vs-right asymmetry
                off_mean = sum(abs(r - target_stem) for r in runs) / len(runs)
                off_frac = sum(1 for r in runs if r != target_stem) / len(runs)
                thin_pen = sum(1 for r in runs if r < target_stem) / len(runs)
                asym = _stem_asymmetry(grid, max_w)
                h_pen = abs(gh - ref_h) * 3.0 if ref_h else 0.0
                score = off_mean * 12.0 + off_frac * 6.0 + thin_pen * 8.0 + asym * 10.0 + h_pen + abs(dt) * 0.04
                if best is None or score < best[0]:
                    best = (score, x0, y0, w, gh, grid)

        if best is not None:
            _, x0, y0, w, gh, grid = best
            gx = x0 - (ox // S)
            gy = target_baseline + (y0 - (oy // S))
            if gy < 0:
                clip = -gy
                grid = grid[clip:]
                gh = len(grid)
                gy = 0
            if gy + gh > font_height + 2:
                gh = max(1, font_height + 2 - gy)
                grid = grid[:gh]
            bits = pack_grid(grid)
            adv = fixed_adv
            if w >= adv:
                adv = w + 2
                gx = 1
            elif center_x:
                gx = (adv - w) // 2
            else:
                if gx < 0:
                    gx = 0
                if gx + w > adv:
                    gx = adv - w
            return gx, gy, w, gh, adv, bits

    # Fallback path for punctuation / non-alphanumeric glyphs
    cw = max(80, fixed_adv * 4)
    ch_box = max(80, font_height * 3)
    ox = cw // 3
    oy = ch_box // 2  # baseline y in canvas

    gray = Image.new("L", (cw, ch_box), 0)
    d = ImageDraw.Draw(gray)
    d.text((ox, oy), ch, font=font, fill=255, anchor="ls")
    raw_bbox = gray.getbbox()
    if not raw_bbox:
        return 0, max(0, target_baseline - 1), 1, 1, fixed_adv, b"\x00"

    img = gray.point(lambda p: 255 if p >= threshold else 0, mode="1")
    bbox = img.getbbox()
    if not bbox:
        return 0, max(0, target_baseline - 1), 1, 1, fixed_adv, b"\x00"

    x0, y0, x1, y1 = bbox
    w = x1 - x0
    gh = y1 - y0
    px = img.load()
    grid = [[1 if px[x0 + c, y0 + r] else 0 for c in range(w)] for r in range(gh)]
    if sym_h and w > 1:
        for r in range(gh):
            for c in range(w // 2):
                grid[r][w - 1 - c] = grid[r][c]
    if sym_v and gh > 1:
        for r in range(gh // 2):
            grid[gh - 1 - r] = grid[r][:]

    gx = x0 - ox
    gy = target_baseline + (y0 - oy)
    if gy < 0:
        clip = -gy
        grid = grid[clip:]
        gh = len(grid)
        gy = 0
    if gy + gh > font_height + 2:
        gh = max(1, font_height + 2 - gy)
        grid = grid[:gh]

    bits = pack_grid(grid)
    adv = fixed_adv
    if w >= adv:
        adv = w + 2
        gx = 1
    elif center_x:
        gx = (adv - w) // 2
    else:
        if gx < 0:
            gx = 0
        if gx + w > adv:
            gx = adv - w

    return gx, gy, w, gh, adv, bits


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


def mirror_entry_h(entry):
    cp, gx, gy, w, gh, adv, bits = entry
    grid = unpack_grid(w, gh, bits)
    mgrid = [row[::-1] for row in grid]
    mgx = max(0, adv - gx - w)
    return mgx, gy, w, gh, adv, pack_grid(mgrid)


def mirror_entry_v(entry):
    cp, gx, gy, w, gh, adv, bits = entry
    grid = unpack_grid(w, gh, bits)
    mgrid = grid[::-1]
    return gx, gy, w, gh, adv, pack_grid(mgrid)


def enforce_entry_sym(entry, sym_h=False, sym_v=False):
    """Enforce exact pixel symmetry on an existing (FogSans Unicode) glyph entry."""
    cp, gx, gy, w, gh, adv, bits = entry
    if w <= 1 or gh <= 1:
        return gx, gy, w, gh, adv, bits
    grid = unpack_grid(w, gh, bits)
    if sym_h:
        # Mirror left half onto right half (exact preservation of stroke thickness)
        for r in range(gh):
            for c in range(w // 2):
                grid[r][w - 1 - c] = grid[r][c]
    if sym_v:
        # Mirror top half onto bottom half
        for r in range(gh // 2):
            grid[gh - 1 - r] = grid[r][:]
    return gx, gy, w, gh, adv, pack_grid(grid)


# Hand-tuned 12px-cap pixel-grid glyphs for HelpFont:
# - Digits 0-9 (8x12): eliminates 1px diagonal pinches and matches 2px strokes everywhere
# - Symmetric uppercase A/M/O/V/W/X/Y: guarantees exact left-right pixel symmetry at 16px
HELP_GLYPHS_12 = {
    "0": [
        "..####..",
        ".######.",
        "##....##",
        "##...###",
        "##..####",
        "##.#####",
        "#####.##",
        "####..##",
        "###...##",
        "##....##",
        ".######.",
        "..####..",
    ],
    "1": [
        "..###...",
        ".####...",
        "##.##...",
        "#..##...",
        "...##...",
        "...##...",
        "...##...",
        "...##...",
        "...##...",
        "...##...",
        "########",
        "########",
    ],
    "2": [
        "..####..",
        ".######.",
        "##....##",
        "##....##",
        ".....###",
        "....###.",
        "...###..",
        "..###...",
        ".###....",
        "###.....",
        "########",
        "########",
    ],
    "3": [
        ".#####..",
        "#######.",
        "##....##",
        "......##",
        ".....##.",
        "...###..",
        ".....##.",
        "......##",
        "......##",
        "##....##",
        "#######.",
        ".#####..",
    ],
    "4": [
        "...##...",
        "...##...",
        "..###...",
        "..##....",
        ".##..##.",
        ".##..##.",
        "##...##.",
        "##...##.",
        "########",
        "########",
        ".....##.",
        ".....##.",
    ],
    "5": [
        ".#######",
        ".#######",
        ".##.....",
        ".##.....",
        ".#####..",
        ".######.",
        "......##",
        "......##",
        "......##",
        "##....##",
        ".######.",
        "..####..",
    ],
    "6": [
        "...###..",
        "...###..",
        "..###...",
        ".###....",
        ".#####..",
        "#######.",
        "##....##",
        "##....##",
        "##....##",
        "##....##",
        ".######.",
        "..####..",
    ],
    "7": [
        "########",
        "########",
        ".....###",
        ".....###",
        "....###.",
        "....###.",
        "...###..",
        "...###..",
        "..###...",
        "..###...",
        ".###....",
        ".###....",
    ],
    "8": [
        "..####..",
        ".######.",
        "##....##",
        "##....##",
        ".##..##.",
        "..####..",
        ".######.",
        "##....##",
        "##....##",
        "##....##",
        ".######.",
        "..####..",
    ],
    "9": [
        "..####..",
        ".######.",
        "##....##",
        "##....##",
        "##....##",
        "##....##",
        ".#######",
        "..######",
        "....###.",
        "...###..",
        "..###...",
        "..###...",
    ],
    "A": [
        "...##...",
        "...##...",
        "..####..",
        "..####..",
        ".##..##.",
        ".##..##.",
        ".##..##.",
        "########",
        "########",
        "##....##",
        "##....##",
        "##....##",
    ],
    "M": [
        "###...###",
        "###...###",
        "###...###",
        "####.####",
        "####.####",
        "##.###.##",
        "##.###.##",
        "##..#..##",
        "##..#..##",
        "##.....##",
        "##.....##",
        "##.....##",
    ],
    "O": [
        "..####..",
        ".######.",
        "##....##",
        "##....##",
        "##....##",
        "##....##",
        "##....##",
        "##....##",
        "##....##",
        "##....##",
        ".######.",
        "..####..",
    ],
    "V": [
        "##....##",
        "##....##",
        "##....##",
        "##....##",
        ".##..##.",
        ".##..##.",
        ".##..##.",
        "..####..",
        "..####..",
        "..####..",
        "...##...",
        "...##...",
    ],
    "W": [
        "##......##",
        "##......##",
        "##......##",
        "##..##..##",
        "##..##..##",
        ".##.##.##.",
        ".##.##.##.",
        ".########.",
        ".###..###.",
        "..##..##..",
        "..##..##..",
        "..##..##..",
    ],
    "X": [
        "##....##",
        "##....##",
        ".##..##.",
        ".##..##.",
        "..####..",
        "...##...",
        "...##...",
        "..####..",
        ".##..##.",
        ".##..##.",
        "##....##",
        "##....##",
    ],
    "Y": [
        "##....##",
        "##....##",
        ".##..##.",
        ".##..##.",
        "..####..",
        "..####..",
        "...##...",
        "...##...",
        "...##...",
        "...##...",
        "...##...",
        "...##...",
    ],
}


def pack_ascii_bitmap(rows, target_baseline, fixed_adv):
    gh = len(rows)
    w = len(rows[0])
    gy = target_baseline - gh
    adv = max(fixed_adv, w + 1)
    gx = (adv - w) // 2
    nbytes = (w * gh + 7) // 8
    bits = bytearray(nbytes)
    for yy, row in enumerate(rows):
        for xx, ch in enumerate(row):
            if ch == "#":
                dbo = yy * w + (w - 1 - xx)
                bits[dbo >> 3] |= 1 << (dbo & 7)
    return gx, gy, w, gh, adv, bytes(bits)


def patch_file(cc_path, ttf_path, px_size, text_weight, digit_weight, threshold, fixed_adv,
               bold_chars, text_stem, digit_stem):
    rel = os.path.relpath(cc_path, "db48x")
    base_text = subprocess.check_output(["git", "-C", "db48x", "show", f"upstream/stable:{rel}"], text=True)
    font_name, height, ranges, tail = parse_sparse_cc(base_text)

    baseline = None
    for _, glyphs in ranges:
        for cp, x, y, w, gh, a, _ in glyphs:
            if cp == ord("0"):
                baseline = y + gh
                break
    assert baseline is not None

    f_text = make_font(ttf_path, px_size, text_weight)
    f_bold = make_font(ttf_path, px_size, digit_weight)
    f_text_4x = make_font(ttf_path, px_size * 4, text_weight)
    f_bold_4x = make_font(ttf_path, px_size * 4, digit_weight)
    # Render all 10 digits with identical size/weight/threshold for 10/10 stroke uniformity
    widths = []
    for dch in "0123456789":
        _, _, w, gh, _, _ = render_glyph(
            f_bold, dch, baseline, height, fixed_adv, threshold,
            center_x=True, font_4x=f_bold_4x, target_stem=digit_stem
        )
        widths.append((w, gh))
    print(
        f"{font_name:11s}: H={height} base={baseline} px={px_size} wt={text_weight}/{digit_weight} "
        f"stem={text_stem}/{digit_stem} thr={threshold} adv={fixed_adv} "
        f"digit_w={min(x[0] for x in widths)}..{max(x[0] for x in widths)} "
        f"digit_h={set(x[1] for x in widths)}"
    )

    # Exact symmetry rules across all 4 font sizes:
    SYM_H_ASCII = set("AHIMOTUVWXYovwx8^|:.+-=_*\"'")
    SYM_V_ASCII = set("HIOX([{<+-=|:*")
    # Horizontal mirror pairs (primary -> mirrored partner)
    H_PAIRS = [
        (ord("("), ord(")")),
        (ord("["), ord("]")),
        (ord("{"), ord("}")),
        (ord("<"), ord(">")),
        (ord("/"), ord("\\")),
        (0x00AB, 0x00BB),  # « »
        (0x2190, 0x2192),  # ← →
        (0x2264, 0x2265),  # ≤ ≥
        (0x2308, 0x2309),  # ⌈ ⌉
        (0x230A, 0x230B),  # ⌊ ⌋
        (0x27E8, 0x27E9),  # ⟨ ⟩
        (0x25C0, 0x25B6),  # ◀ ▶
        (0x25C1, 0x25B7),  # ◁ ▷
    ]
    V_PAIRS = [
        (0x2191, 0x2193),  # ↑ ↓
        (0x25B2, 0x25BC),  # ▲ ▼
        (0x25B3, 0x25BD),  # △ ▽
    ]
    UNICODE_SYM_H = {0x00D7, 0x00F7, 0x00B1, 0x2212, 0x00B0, 0x2191, 0x2193, 0x2194, 0x2195,
                     0x2261, 0x25B2, 0x25BC, 0x25A0, 0x25A1, 0x25CF, 0x25CB, 0x25C6, 0x25C7}
    UNICODE_SYM_V = {0x00AB, 0x00D7, 0x00F7, 0x2212, 0x2190, 0x2194, 0x2261,
                     0x25C0, 0x25A0, 0x25A1, 0x25CF, 0x25CB, 0x25C6, 0x25C7}

    by_cp = {}
    for _, glyphs in ranges:
        for g in glyphs:
            cp = g[0]
            by_cp[cp] = g
            if 0x20 <= cp <= 0x7E:
                ch = chr(cp)
                is_bold = ch in bold_chars
                use_font = f_bold if is_bold else f_text
                use_font_4x = f_bold_4x if is_bold else f_text_4x
                use_stem = digit_stem if is_bold else text_stem
                # Slightly tighter space for clean 3-digit grouping
                adv = max(4, int(round(fixed_adv * 0.55))) if ch == " " else fixed_adv
                is_digit = "0" <= ch <= "9"
                if font_name == "HelpFont" and ch in HELP_GLYPHS_12:
                    gx, gy, w, gh, a, bits = pack_ascii_bitmap(HELP_GLYPHS_12[ch], baseline, adv)
                else:
                    sh = ch in SYM_H_ASCII
                    sv = ch in SYM_V_ASCII
                    gx, gy, w, gh, a, bits = render_glyph(
                        use_font, ch, baseline, height, adv, threshold=threshold,
                        center_x=(is_digit or sh), sym_h=sh, sym_v=sv,
                        font_4x=use_font_4x, target_stem=use_stem
                    )
                g[1], g[2], g[3], g[4], g[5], g[6] = gx, gy, w, gh, a, bits

    # Symmetrize preserved FogSans Unicode arrows, guillemets, operators
    for cp in UNICODE_SYM_H | UNICODE_SYM_V:
        if cp in by_cp:
            g = by_cp[cp]
            g[1], g[2], g[3], g[4], g[5], g[6] = enforce_entry_sym(
                g, sym_h=(cp in UNICODE_SYM_H), sym_v=(cp in UNICODE_SYM_V)
            )

    # Mirror every paired bracket / arrow / comparison glyph bit-for-bit
    for left_cp, right_cp in H_PAIRS:
        if left_cp in by_cp and right_cp in by_cp:
            rg = by_cp[right_cp]
            rg[1], rg[2], rg[3], rg[4], rg[5], rg[6] = mirror_entry_h(by_cp[left_cp])
    for top_cp, bot_cp in V_PAIRS:
        if top_cp in by_cp and bot_cp in by_cp:
            bg = by_cp[bot_cp]
            bg[1], bg[2], bg[3], bg[4], bg[5], bg[6] = mirror_entry_v(by_cp[top_cp])

    out = emit_sparse_cc(font_name, os.path.basename(ttf_path), height, ranges, tail)
    with open(cc_path, "w") as f:
        f.write(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ttf", default="/System/Library/Fonts/SFNSMono.ttf")
    args = ap.parse_args()

    bold_nums = set("0123456789.,")
    # Quantitative uniform-stem specs (4x subpixel phase-locked to target integer stem):
    # - HelpFont (16px) & ReducedFont (22px): uniform 2px stems across ALL letters & digits (prose/menus/about)
    # - StackFont (30px): crisp 3px letters + bold 4px stack digits
    # - EditorFont (44px): crisp 4px letters + bold 5px digits
    specs = [
        ("db48x/fonts/HelpFont.cc",    16, 560, 560, 128, 10, set(),     2, 2),
        ("db48x/fonts/ReducedFont.cc", 22, 460, 460, 136, 14, set(),     2, 2),
        ("db48x/fonts/StackFont.cc",   30, 500, 620, 140, 19, bold_nums, 3, 4),
        ("db48x/fonts/EditorFont.cc",  44, 480, 580, 140, 27, bold_nums, 4, 5),
    ]
    for path, px, tw, dw, thr, adv, bc, ts, ds in specs:
        patch_file(path, args.ttf, px, tw, dw, thr, adv, bc, ts, ds)


if __name__ == "__main__":
    main()
