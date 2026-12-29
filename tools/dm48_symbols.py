"""Symbols built to exact pixels for the DM48 screen fonts.

Every function takes the font spec p and returns (top, grid) or (top, grid, advance):
top is the first row counted from the top of the capitals, grid a 0/1 numpy array.
p.w is the width of a capital, p.s the stroke, p.t the thin stroke for double lines.
"""
import unicodedata

import numpy as np
from PIL import Image, ImageDraw

S = 16


class Canvas:
    """Supersampled drawing area. Whole-pixel rectangles come out exact."""

    def __init__(self, w, top, bottom):
        self.w, self.top, self.h = w, top, bottom - top
        self.im = Image.new("L", (w * S, self.h * S), 0)
        self.d = ImageDraw.Draw(self.im)

    def rect(self, x, y, w, h, ink=255):
        if w > 0 and h > 0:
            y -= self.top
            self.d.rectangle((x * S, y * S, (x + w) * S - 1, (y + h) * S - 1), fill=ink)

    def poly(self, pts, ink=255):
        self.d.polygon([(x * S, (y - self.top) * S) for x, y in pts], fill=ink)

    def line(self, x0, y0, x1, y1, t):
        dx, dy = x1 - x0, y1 - y0
        n = (dx * dx + dy * dy) ** 0.5
        nx, ny = -dy / n * t / 2, dx / n * t / 2
        self.poly([(x0 + nx, y0 + ny), (x1 + nx, y1 + ny), (x1 - nx, y1 - ny), (x0 - nx, y0 - ny)])

    def disc(self, x, y, w, h, ink=255):
        y -= self.top
        self.d.ellipse((x * S, y * S, (x + w) * S - 1, (y + h) * S - 1), fill=ink)

    def ring(self, x, y, w, h, t):
        self.disc(x, y, w, h)
        self.disc(x + t, y + t, w - 2 * t, h - 2 * t, 0)

    def done(self, sym=""):
        a = np.asarray(self.im, dtype=float).reshape(self.h, S, self.w, S).mean(axis=(1, 3)) / 255
        if "H" in sym:
            a = (a + a[:, ::-1]) / 2
        if "V" in sym:
            a = (a + a[::-1]) / 2
        return self.top, (a >= 0.5).astype(int)


def right_angle(p):
    c = Canvas(p.w, 0, p.cap)
    c.rect(0, 0, p.s, p.cap)
    c.rect(0, p.cap - p.s, p.w, p.s)
    return c.done()


def _angle(p):
    c = Canvas(p.w, 0, p.cap)
    c.rect(0, p.cap - p.s, p.w, p.s)
    c.line(p.s * 0.6, p.cap - p.s / 2, p.w - p.s * 0.6, p.s / 2, p.s)
    return c


def angle(p):
    return _angle(p).done()


def measured_angle(p):
    c = _angle(p)
    r, y = p.w * 0.88, p.cap - p.s / 2           # The arc stays clear of the corner
    pts = [(r * np.cos(a), y - r * np.sin(a)) for a in np.linspace(0, 1.35, 14)]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        c.line(x0, y0, x1, y1, max(1.3, p.s * 0.6))
    return c.done()


def right_triangle(p):
    c = Canvas(p.w + 2, 1, p.cap)
    w = p.w + 2
    c.rect(0, p.cap - p.s, w, p.s)
    c.rect(w - p.s, 1, p.s, p.cap - 1)
    c.line(p.s / 2, p.cap - p.s / 2, w - p.s / 2, 1 + p.s / 2, p.s)
    top, g = c.done()
    return top, g, p.adv + 2


def cap_sign(p):
    top = p.cap // 6
    c = Canvas(p.w, top, p.cap)
    c.disc(0, top, p.w, p.w)
    c.disc(p.s, top + p.s, p.w - 2 * p.s, p.w - 2 * p.s, 0)
    c.rect(0, top + p.w // 2, p.w, p.cap, 0)
    c.rect(0, top + p.w // 2, p.s, p.cap)
    c.rect(p.w - p.s, top + p.w // 2, p.s, p.cap)
    return c.done("H")


def cup_sign(p):
    top, g = cap_sign(p)
    return top, g[::-1]


def identical(p):
    mid, step = (p.cap - p.s) // 2, p.s + round(p.cap * 0.17)
    c = Canvas(p.w, mid - step, mid + step + p.s)
    for y in (mid - step, mid, mid + step):
        c.rect(0, y, p.w, p.s)
    return c.done()


def _circled(p, plus):
    t = min(p.s, 3)
    d = max(p.w + 2, 12)
    d += (d - t) % 2
    top = (p.cap - d + 1) // 2
    c = Canvas(d, top, top + d)
    c.ring(0, top, d, d, t)
    c.rect(1, top + (d - t) / 2, d - 2, t)
    if plus:
        c.rect((d - t) / 2, top + 1, t, d - 2)
    return (*c.done("HV"), max(p.adv, d + 2))


def two_arrows(p, upper_right):
    """A pair of opposite half arrows."""
    gap = p.s if p.s > 2 else 2
    arm = (p.cap - 2 * p.s - gap) // 2
    h = 2 * (arm + p.s) + gap
    g = np.zeros((h, p.w), int)
    g[arm:arm + p.s, :] = 1
    t = p.s + p.s // 2
    for i in range(arm):
        x = p.w - t - 1 - i
        g[arm - 1 - i, max(0, x):x + t] = 1
    g[h - arm - p.s:] = g[:arm + p.s][::-1, ::-1]
    return (p.cap - h) // 2, g if upper_right else g[:, ::-1]


def up_down_base(p, updown):
    top, g = updown
    bar = np.ones((p.s, g.shape[1]), int)
    return top, np.vstack([g[:-p.s - 1], np.zeros((1, g.shape[1]), int), bar])


def integral_top(p):
    x = (p.w - p.s) // 2
    c = Canvas(p.w, -p.cap_y + 1, p.line - p.cap_y)
    top = c.top
    c.rect(x, top + p.s // 2, p.s, p.line)
    c.rect(x + p.s // 2, top, p.w - x - p.s, p.s)
    c.rect(p.w - p.s, top + p.s // 2, p.s, p.s)
    return c.done()


def integral_bottom(p):
    top, g = integral_top(p)
    return top - 1, g[::-1, ::-1]


# ----------------------------------------------------------------------------
#   Shapes that keep the box they had, so menu markers stay where they were
# ----------------------------------------------------------------------------

def triangle_right(w, h):
    g = np.zeros((h, w), int)
    for r in range(h):
        g[r, :max(1, round(w * (1 - abs(2 * r + 1 - h) / h) + 0.49))] = 1
    return g


def outline(w, h, t):
    g = np.ones((h, w), int)
    g[t:h - t, t:w - t] = 0
    return g


def circle(w, h, t=None):
    c = Canvas(w, 0, h)
    if t:
        c.ring(0, 0, w, h, t)
    else:
        c.disc(0, 0, w, h)
    return c.done("HV")[1]


def lozenge(w, h, t):
    c = Canvas(w, 0, h)
    k = t * 1.5
    c.poly([(w / 2, 0), (w, h / 2), (w / 2, h), (0, h / 2)])
    c.poly([(w / 2, k * h / w), (w - k, h / 2), (w / 2, h - k * h / w), (k, h / 2)], 0)
    return c.done("HV")[1]


def boxed(ch, w, h, p):
    """Pixels of a geometric shape inside a w x h box."""
    if ch in "▶►":
        return triangle_right(w, h)
    if ch in "◀◄":
        return triangle_right(w, h)[:, ::-1]
    if ch == "▲":
        return triangle_right(h, w).T[::-1]
    if ch == "▼":
        return triangle_right(h, w).T
    if ch in "■▪▬":
        return np.ones((h, w), int)
    if ch in "□▫":
        return outline(w, h, p.s if ch == "□" else max(1, p.s - 1))
    if ch == "●":
        return circle(w, h)
    if ch in "○◦":
        return circle(w, h, p.s if ch == "○" else max(1, p.s - 1))
    if ch == "◊":
        return lozenge(w, h, p.s)
    raise KeyError(ch)


# ----------------------------------------------------------------------------
#   Planets and faces
# ----------------------------------------------------------------------------

def _planet(p, ring_top, d, parts):
    c = Canvas(p.w + (p.w + p.s) % 2, 0, p.cap)
    w = c.w
    c.ring((w - d) / 2, ring_top, d, d, p.s)
    for x, y, pw, ph in parts(w, (w - p.s) / 2):
        c.rect(x, y, pw, ph)
    return c.done("H")


def planet(ch, p):
    d = round(p.cap * 0.58)
    d += (d - p.w) % 2
    s, cap = p.s, p.cap
    bar = max(s, round(p.w * 0.7))
    bar += (bar - p.w) % 2
    if ch == "♀":
        y = d + (cap - d - s) // 2
        return _planet(p, 0, d, lambda w, x: [(x, d - 1, s, cap - d + 1), ((w - bar) / 2, y, bar, s)])
    if ch == "♁":
        top, g = planet("♀", p)
        return top, g[::-1]
    if ch == "☿":
        k = max(1, round(cap * 0.14))
        d2 = round(cap * 0.5)
        d2 += (d2 - p.w) % 2
        y = k + d2 + (cap - k - d2 - s) // 2
        return _planet(p, k, d2, lambda w, x: [((w - d2) / 2, 0, s, k + 1), ((w + d2) / 2 - s, 0, s, k + 1),
                                               (x, k + d2 - 1, s, cap - k - d2 + 1), ((w - bar) / 2, y, bar, s)])
    if ch == "☉":
        c = Canvas(cap, 0, cap)
        c.ring(0, 0, cap, cap, s)
        dot = s + (cap - s) % 2
        c.rect((cap - dot) / 2, (cap - dot) / 2, dot, dot)
        return (*c.done("HV"), cap + 2)
    raise KeyError(ch)


def face(p, dark):
    n = p.cap
    c = Canvas(n, 0, n)
    c.disc(0, 0, n, n)
    t = max(1, p.s - 1)
    if not dark:
        c.disc(t, t, n - 2 * t, n - 2 * t, 0)
    ink = 0 if dark else 255
    e = max(1, round(n / 9))
    for x in (n // 3 - e // 2 - (e > 2), n - n // 3 + e // 2 + (e > 2) - e):
        c.rect(x, round(n * 0.3), e, round(e * 1.6), ink)
    y = round(n * 0.62)
    k = max(1, round(n / 12))
    q = n // 4
    c.rect(q, y, k, k, ink)
    c.rect(n - q - k, y, k, k, ink)
    c.rect(q + k, y + k, n - 2 * (q + k), k, ink)
    return (*c.done("H"), n + 2)


# ----------------------------------------------------------------------------
#   Box drawing and blocks: full advance and line height, so they join up
# ----------------------------------------------------------------------------

def box_drawing(ch, p):
    words = unicodedata.name(ch).replace("BOX DRAWINGS ", "").replace("LIGHT ", "SINGLE ")
    arms = dict.fromkeys("LRUD", 0)
    parts = words.split(" AND ")
    if len(parts) == 1:
        weight, rest = (parts[0].split(" ", 1) if parts[0].split()[0] in ("SINGLE", "DOUBLE")
                        else (parts[0].split()[-1], parts[0]))
        parts = [f"{rest} {weight}"]
    elif parts[0].split()[0] in ("SINGLE", "DOUBLE"):
        weight, first = parts[0].split(" ", 1)
        parts = [f"{first} {weight}", f"{parts[1]} {weight}"]
    elif parts[1].split()[-1] in ("SINGLE", "DOUBLE") and parts[0].split()[-1] not in ("SINGLE", "DOUBLE"):
        parts[0] += " " + parts[1].split()[-1]
    for part in parts:
        n = 2 if "DOUBLE" in part else 1
        for word, keys in (("LEFT", "L"), ("RIGHT", "R"), ("UP", "U"), ("DOWN", "D"),
                           ("HORIZONTAL", "LR"), ("VERTICAL", "UD")):
            if word in part.split():
                for k in keys:
                    arms[k] = n
    W, H, s, t = p.adv, p.line, p.s, p.t
    g = np.zeros((H, W), int)

    def lanes(size, n):
        """Pixel ranges of a single or double line across the middle of size."""
        if n < 2:
            a = (size - s) // 2
            return [(a, a + s)]
        a = (size - s - 2 * t) // 2
        return [(a, a + t), (a + t + s, a + 2 * t + s)]

    vert, horiz = max(arms["U"], arms["D"]), max(arms["L"], arms["R"])
    vl, hl = lanes(W, vert or horiz), lanes(H, horiz or vert)
    for k in "LR":
        if arms[k]:
            other = "R" if k == "L" else "L"
            for i, (a, b) in enumerate(hl):
                if not vert:
                    x0, x1 = (0, W // 2) if k == "L" else (W // 2, W)
                else:
                    # Reach the near vertical lane when that side continues, else the far one
                    corner = "U" if i == 0 else "D"
                    near = arms[corner] and (len(hl) == 2 or arms["U"] and arms["D"])
                    if k == "L":
                        x0, x1 = 0, (vl[0] if near else vl[-1])[1]
                    else:
                        x0, x1 = (vl[-1] if near else vl[0])[0], W
                g[a:b, x0:x1] = 1
    for k in "UD":
        if arms[k]:
            for i, (a, b) in enumerate(vl):
                if not horiz:
                    y0, y1 = (0, H // 2) if k == "U" else (H // 2, H)
                else:
                    corner = "L" if i == 0 else "R"
                    near = arms[corner] and (len(vl) == 2 or arms["L"] and arms["R"])
                    if k == "U":
                        y0, y1 = 0, (hl[0] if near else hl[-1])[1]
                    else:
                        y0, y1 = (hl[-1] if near else hl[0])[0], H
                g[y0:y1, a:b] = 1
    return -p.cap_y, g, W


def block(ch, p):
    W, H = p.adv, p.line
    g = np.ones((H, W), int)
    y, x = np.mgrid[0:H, 0:W]
    k = max(1, p.s // 2)
    y, x = y // k, x // k
    if ch == "▀":
        g[H // 2:] = 0
    elif ch == "▄":
        g[:H // 2] = 0
    elif ch == "▌":
        g[:, W // 2:] = 0
    elif ch == "▐":
        g[:, :W // 2] = 0
    elif ch == "░":
        g = ((x + 2 * (y % 2)) % 4 == 0).astype(int)
    elif ch == "▒":
        g = ((x + y) % 2).astype(int)
    elif ch == "▓":
        g = ((x + 2 * (y % 2)) % 4 != 0).astype(int)
    return -p.cap_y, g, W


SHAPES = {
    "∟": right_angle,
    "∠": angle,
    "∡": measured_angle,
    "⊿": right_triangle,
    "∩": cap_sign,
    "∪": cup_sign,
    "≡": identical,
    "⊕": lambda p: _circled(p, True),
    "⊖": lambda p: _circled(p, False),
    "⇄": lambda p: two_arrows(p, True),
    "⇆": lambda p: two_arrows(p, False),
    "⌠": integral_top,
    "⌡": integral_bottom,
    "☺": lambda p: face(p, False),
    "☻": lambda p: face(p, True),
}
SHAPES.update({c: (lambda p, c=c: planet(c, p)) for c in "♀♁☿☉"})
SHAPES.update({chr(c): (lambda p, c=chr(c): box_drawing(c, p)) for c in range(0x2500, 0x2580)
               if "DASH" not in unicodedata.name(chr(c)) and "HEAVY" not in unicodedata.name(chr(c))
               and "ARC" not in unicodedata.name(chr(c)) and "DIAGONAL" not in unicodedata.name(chr(c))})
SHAPES.update({c: (lambda p, c=c: block(c, p)) for c in "▀▄█▌▐░▒▓"})
BOXED = "▶►◀◄▲▼■▪▬□▫●○◦◊"
