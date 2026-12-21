"""Neon drawing on black with OpenCV: glow, anti-aliased shapes, hook text with coloured keywords, live counters.

Markup for text:  "Every bounce *DOUBLES* it"  -> *word* uses the accent colour
                  "{#ff4060}RED{} vs {#40a0ff}BLUE{}"  -> explicit colours
"""
import colorsys
import os
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHIFT = 4
ONE = 1 << SHIFT

FONT_PATHS = [os.path.join(HERE, "Anton-Regular.ttf"), "C:/Windows/Fonts/impact.ttf", "C:/Windows/Fonts/arialbd.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]


def font_path():
    for p in FONT_PATHS:
        if os.path.isfile(p):
            return p
    return None


_FONTS = {}
INTER = False                        # the 2D simulations switch this on; the 3D videos keep Anton


def use_inter():
    global INTER
    INTER = True


def font(size):
    key = (size, INTER)
    if key not in _FONTS:
        f = None
        if INTER:
            try:
                f = ImageFont.truetype(os.path.join(HERE, "Inter.woff2"), size)
                f.set_variation_by_axes([32, 800])                      # Inter ExtraBold
            except (OSError, NotImplementedError):                      # no file / Pillow without woff2: the old font
                f = None
        p = font_path()
        _FONTS[key] = f or (ImageFont.truetype(p, size) if p else ImageFont.load_default())
    return _FONTS[key]


def hsv(h, s=0.85, v=1.0):
    r, g, b = colorsys.hsv_to_rgb(h % 1.0, s, v)
    return (int(r * 255), int(g * 255), int(b * 255))


def hsv_arr(h, s=0.85, v=1.0):
    """vectorised hsv -> uint8 rgb (n, 3)"""
    h = (np.asarray(h, np.float64) % 1.0) * 6
    i = np.floor(h).astype(int) % 6
    f = h - np.floor(h)
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    vv = np.full_like(h, v)
    r = np.choose(i, [vv, q, p, p, t, vv])
    g = np.choose(i, [t, vv, vv, q, p, p])
    b = np.choose(i, [p, p, t, vv, vv, q])
    return (np.stack([r, g, b], 1) * 255).astype(np.uint8)


def hexcol(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


NEON = [(255, 60, 90), (40, 220, 255), (255, 210, 40), (120, 255, 90), (190, 90, 255), (255, 130, 40),
        (255, 80, 200), (60, 140, 255)]


class Layout:
    def __init__(self, W, H, cx, cy, s, hook_y, hook_size, counter_y, counter_size, maxw):
        self.W, self.H, self.cx, self.cy, self.s = W, H, cx, cy, s
        self.hook_y, self.hook_size, self.counter_y, self.counter_size, self.maxw = hook_y, hook_size, counter_y, counter_size, maxw


LAYOUTS = {                                                   # base sizes (1080 on the short side)
    "16:9": Layout(1920, 1080, 960, 540, 1.24, 540, 44, 540, 50, 440),       # arena fills the height, text left and right
    "9:16": Layout(1080, 1920, 540, 1010, 1.25, 330, 62, 1676, 62, 980),
    "thumb": Layout(1280, 720, 640, 372, 0.66, 0, 0, 0, 0, 1200),
}
RES = {"720p": 720, "1080p": 1080, "1440p": 1440, "4k": 2160, "2160p": 2160}


def layout(aspect="16:9", res="1080p"):
    """the base layout scaled so the short side is 720 / 1080 / 1440 / 2160 px: everything is drawn natively at that size."""
    b = LAYOUTS[aspect]
    q = RES.get(str(res).lower(), 1080) / 1080.0
    if q == 1.0:
        return b
    r = lambda v: int(round(v * q))                                         # noqa: E731
    W, H = r(b.W) // 2 * 2, r(b.H) // 2 * 2
    return Layout(W, H, r(b.cx), r(b.cy), b.s * q, r(b.hook_y), r(b.hook_size), r(b.counter_y), r(b.counter_size),
                  r(b.maxw))


def parse(markup, base=(255, 255, 255), accent=(255, 214, 40)):
    """-> list of (text, colour)"""
    out = []
    for tok in re.split(r"(\{#[0-9a-fA-F]{6}\}.*?\{\}|\*[^*]+\*)", markup):
        if not tok:
            continue
        if tok.startswith("{#"):
            out.append((tok[9:-2], hexcol(tok[2:8])))
        elif tok.startswith("*") and tok.endswith("*") and len(tok) > 1:
            out.append((tok[1:-1], accent))
        else:
            out.append((tok, base))
    return out


_TEXT = {}


def text_image(markup, size, maxw, accent=(255, 214, 40), stroke=None):
    """RGBA numpy image of (possibly multi-line, word-wrapped) markup, black outline. Cached."""
    key = (markup, size, maxw, accent, stroke, INTER)
    if key in _TEXT:
        return _TEXT[key]
    f = font(size)
    stroke = stroke if stroke is not None else max(2, size // 12)
    lines, cur, curw = [], [], 0
    space = f.getlength(" ")
    for para in markup.split("\n"):
        words = []
        for txt, col in parse(para, accent=accent):
            for w in re.split(r"( )", txt):
                if w == " ":
                    words.append((None, col))
                elif w:
                    words.append((w, col))
        cur, curw = [], 0
        for w, col in words:
            if w is None:
                if cur:
                    cur.append((" ", col))
                    curw += space
                continue
            wl = f.getlength(w)
            if curw + wl > maxw and cur:
                glued = []
                while cur and cur[-1][0] != " ":                  # "*EARTH*?" stays together
                    glued.insert(0, cur.pop())
                if not cur:
                    cur, glued = glued, []
                gw = sum(f.getlength(q[0]) for q in glued)
                curw -= gw
                while cur and cur[-1][0] == " ":
                    curw -= space
                    cur.pop()
                lines.append((cur, curw))
                cur, curw = glued, gw
            cur.append((w, col))
            curw += wl
        lines.append((cur, curw))
    asc, desc = f.getmetrics()
    lh = asc + desc
    W = int(max([w for _, w in lines] + [1]) + stroke * 2 + 4)
    H = int(lh * len(lines) + stroke * 2 + 4)
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    y = stroke + 2
    for parts, lw in lines:
        x = (W - lw) / 2
        for w, col in parts:
            d.text((x, y), w, font=f, fill=col + (255,), stroke_width=stroke, stroke_fill=(0, 0, 0, 255))
            x += f.getlength(w)
        y += lh
    arr = np.asarray(im)
    if len(_TEXT) > 600:
        _TEXT.clear()
    _TEXT[key] = arr
    return arr


def blit(dst, src, x, y, alpha=1.0, scale=1.0):
    """alpha blend RGBA src with its top-left at (x, y) (clipped)."""
    if scale != 1.0:
        h, w = src.shape[:2]
        src = cv2.resize(src, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_LINEAR)
    x, y = int(round(x)), int(round(y))
    h, w = src.shape[:2]
    H, W = dst.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return
    s = src[y0 - y:y1 - y, x0 - x:x1 - x]
    a = s[..., 3:4].astype(np.float32) * (alpha / 255.0)
    region = dst[y0:y1, x0:x1].astype(np.float32)
    dst[y0:y1, x0:x1] = (region * (1 - a) + s[..., :3].astype(np.float32) * a).astype(np.uint8)


class Canvas:
    def __init__(self, aspect="16:9", bg=(3, 3, 6), watermark="", res="1080p"):
        self.L = layout(aspect, res)
        L = self.L
        self.aspect = aspect
        use_inter()
        yy, xx = np.mgrid[0:L.H, 0:L.W].astype(np.float32)
        d = np.hypot((xx - L.cx) / L.W, (yy - L.cy) / L.H)
        glow = np.clip(1.0 - d * 1.6, 0, 1)[..., None]
        base = np.array(bg, np.float32)
        self.bg = np.clip(base * (0.6 + 0.6 * glow), 0, 255).astype(np.uint8)        # near-black, deep colours
        self.img = self.bg.copy()
        self.watermark = watermark

    # -------------------------------------------------- transforms
    def P(self, x, y):
        L = self.L
        return int(round((L.cx + x * L.s) * ONE)), int(round((L.cy + y * L.s) * ONE))

    def Ps(self, pts):
        L = self.L
        pts = np.asarray(pts, np.float64)
        return np.round(np.stack([(L.cx + pts[:, 0] * L.s) * ONE, (L.cy + pts[:, 1] * L.s) * ONE], 1)).astype(np.int32)

    def S(self, r):
        return r * self.L.s

    def begin(self):
        np.copyto(self.img, self.bg)
        if self.watermark:
            t = text_image(self.watermark, int(26 * self.L.s), 900)
            blit(self.img, t, int(self.L.cx - t.shape[1] / 2), int(self.L.cy - t.shape[0] / 2), alpha=0.10)

    # -------------------------------------------------- shapes
    def circle(self, p, r, col, thick=-1):
        x, y = self.P(*p)
        rr = int(round(self.S(r) * ONE))
        if rr <= 0:
            return
        t = -1 if thick < 0 else max(1, int(round(self.S(thick))))
        cv2.circle(self.img, (x, y), rr, tuple(int(c) for c in col), t, cv2.LINE_AA, SHIFT)

    def sprite(self, im, p, angle=0.0):
        """painted object (RGBA, already in pixels) centred on a world point."""
        if angle:
            import props
            im = props.spin(im, angle)
        x, y = self.L.cx + p[0] * self.L.s, self.L.cy + p[1] * self.L.s
        h, w = im.shape[:2]
        x, y = int(round(x - w / 2)), int(round(y - h / 2))
        H, W = self.img.shape[:2]
        x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
        if x1 <= x0 or y1 <= y0:
            return
        s = im[y0 - y:y1 - y, x0 - x:x1 - x]
        a = s[..., 3:4].astype(np.uint16)
        reg = self.img[y0:y1, x0:x1]
        reg[:] = ((reg * (255 - a) + s[..., :3] * a + 127) // 255).astype(np.uint8)

    def ellipse(self, c, rx, ry, angle, col, thick=3):
        s = self.S
        cv2.ellipse(self.img, self.P(*c), (int(s(rx) * ONE), int(s(ry) * ONE)), float(np.degrees(angle)), 0, 360,
                    tuple(int(v) for v in col), max(1, int(round(s(thick)))), cv2.LINE_AA, SHIFT)

    def texture(self, tex, half, clip):
        """square picture covering [-half, half] in world units, cut to the outline `clip`."""
        L = self.L
        n = int(round(2 * half * L.s))
        x, y = int(round(L.cx - half * L.s)), int(round(L.cy - half * L.s))
        im = cv2.resize(tex, (n, n), interpolation=cv2.INTER_AREA if n < tex.shape[0] else cv2.INTER_LINEAR)
        x0, y0, x1, y1 = max(0, x), max(0, y), min(L.W, x + n), min(L.H, y + n)
        mask = np.zeros((L.H, L.W), np.uint8)
        cv2.fillPoly(mask, [self.Ps(clip).reshape(-1, 1, 2)], 255, cv2.LINE_AA, SHIFT)
        sub = im[y0 - y:y1 - y, x0 - x:x1 - x]
        m = (mask[y0:y1, x0:x1] > 127) & (sub.max(2) > 0)
        self.img[y0:y1, x0:x1][m] = sub[m]

    def sky(self, top, bottom):
        t = np.linspace(0, 1, self.L.H, dtype=np.float32)[:, None]
        c = np.array(top, np.float32) * (1 - t) + np.array(bottom, np.float32) * t
        self.img[:] = c[:, None, :].astype(np.uint8)

    def circles(self, X, R, COL, outline=None, shine=True):
        """many balls; tiny ones are stamped as pixels (fast for 40k)."""
        if not len(R):
            return
        L = self.L
        px = L.cx + X[:, 0] * L.s
        py = L.cy + X[:, 1] * L.s
        rs = R * L.s
        small = rs < 1.6
        if small.any():
            xi, yi = px[small].astype(np.int32), py[small].astype(np.int32)
            ok = (xi >= 1) & (yi >= 1) & (xi < L.W - 1) & (yi < L.H - 1)
            xi, yi, cc = xi[ok], yi[ok], COL[small][ok]
            self.img[yi, xi] = cc
            self.img[yi, xi + 1] = cc
            self.img[yi + 1, xi] = cc
            self.img[yi + 1, xi + 1] = cc
        big = np.nonzero(~small)[0]
        if len(big):
            X16 = np.round(px[big] * ONE).astype(np.int64)
            Y16 = np.round(py[big] * ONE).astype(np.int64)
            R16 = np.round(rs[big] * ONE).astype(np.int64)
            cols = COL[big].tolist()
            img = self.img
            aa = cv2.LINE_AA if len(big) < 6000 else cv2.LINE_8
            for k in range(len(big)):
                cv2.circle(img, (int(X16[k]), int(Y16[k])), int(R16[k]), cols[k], -1, aa, SHIFT)
            glossy = np.nonzero(R16 >= max(4.0, 9.5 * self.L.s) * ONE)[0] if shine else ()    # glossy highlight: they read as real balls
            if len(glossy) and len(glossy) < 9000:
                shine = glossy
                hc = (COL[big][shine].astype(np.int32) * 55 // 100 + 112).tolist()
                off = (R16[shine] * 30) // 100
                rr = (R16[shine] * 28) // 100
                for j, k in enumerate(shine):
                    cv2.circle(img, (int(X16[k] - off[j]), int(Y16[k] - off[j])), int(rr[j]), hc[j], -1, aa, SHIFT)
            if outline is not None:
                oc = tuple(int(c) for c in outline)
                for k in range(len(big)):
                    if R16[k] > 5 * ONE:
                        cv2.circle(img, (int(X16[k]), int(Y16[k])), int(R16[k]), oc, 1, cv2.LINE_AA, SHIFT)

    def line(self, a, b, col, thick=2):
        cv2.line(self.img, self.P(*a), self.P(*b), tuple(int(c) for c in col), max(1, int(round(self.S(thick)))),
                 cv2.LINE_AA, SHIFT)

    def lines(self, A, B, COL, thick=1):
        pa, pb = self.Ps(A), self.Ps(B)
        t = max(1, int(round(self.S(thick))))
        cols = np.asarray(COL).tolist()
        for k in range(len(pa)):
            cv2.line(self.img, (int(pa[k, 0]), int(pa[k, 1])), (int(pb[k, 0]), int(pb[k, 1])), cols[k], t, cv2.LINE_AA, SHIFT)

    def poly(self, pts, col, thick=3, closed=True, fill=False):
        p = self.Ps(pts).reshape(-1, 1, 2)
        c = tuple(int(x) for x in col)
        if fill:
            cv2.fillPoly(self.img, [p], c, cv2.LINE_AA, SHIFT)
        else:
            cv2.polylines(self.img, [p], closed, c, max(1, int(round(self.S(thick)))), cv2.LINE_AA, SHIFT)

    def arc(self, c, R, a0, a1, col, thick=6):
        """arc from angle a0 to a1 (radians, a1 > a0)."""
        x, y = self.P(*c)
        rr = int(round(self.S(R) * ONE))
        cv2.ellipse(self.img, (x, y), (rr, rr), 0, np.degrees(a0), np.degrees(a1), tuple(int(v) for v in col),
                    max(1, int(round(self.S(thick)))), cv2.LINE_AA, SHIFT)

    def rect(self, x0, y0, x1, y1, col, thick=-1):
        a, b = self.P(x0, y0), self.P(x1, y1)
        t = -1 if thick < 0 else max(1, int(round(self.S(thick))))
        cv2.rectangle(self.img, a, b, tuple(int(c) for c in col), t, cv2.LINE_AA, SHIFT)

    def trail(self, pts, col, thick=3, fade=True):
        if len(pts) < 2:
            return
        p = self.Ps(pts)
        n = len(p)
        col = np.asarray(col, np.float32)
        t = max(1, int(round(self.S(thick))))
        for k in range(1, n):
            f = k / n if fade else 1
            c = tuple(int(v) for v in col * f)
            cv2.line(self.img, (int(p[k - 1, 0]), int(p[k - 1, 1])), (int(p[k, 0]), int(p[k, 1])), c, t, cv2.LINE_AA, SHIFT)

    def grid(self, colors, x0, y0, size):
        """colours (n, m, 3) drawn as cells into the square from world (x0, y0) with world size."""
        L = self.L
        X0, Y0 = int(round(L.cx + x0 * L.s)), int(round(L.cy + y0 * L.s))
        S = int(round(size * L.s))
        im = cv2.resize(colors.astype(np.uint8), (S, S), interpolation=cv2.INTER_NEAREST)
        self.img[Y0:Y0 + S, X0:X0 + S] = im

    def label(self, txt, p, size, col=(255, 255, 255)):
        """small number/label centred on a world point (brick hit points, ball numbers)."""
        t = text_image(f"{{#{col[0]:02x}{col[1]:02x}{col[2]:02x}}}{txt}{{}}", max(8, int(size * self.L.s)), 4000,
                       stroke=max(1, int(size * self.L.s) // 10))
        x, y = self.P(*p)
        blit(self.img, t, x // ONE - t.shape[1] // 2, y // ONE - t.shape[0] // 2)

    # -------------------------------------------------- post / UI
    def quake(self, k, t):
        """camera shake after a hard hit (before the text is written, so the text stays still)"""
        if k > 0.02:
            a = min(1.0, k) ** 1.5 * 17 * self.L.s
            M = np.float32([[1, 0, a * np.sin(t * 71)], [0, 1, a * np.cos(t * 83)]])
            self.img[:] = cv2.warpAffine(self.img, M, (self.L.W, self.L.H), borderMode=cv2.BORDER_REPLICATE)

    def glow(self, gain=0.9, sigma=7):
        L = self.L
        small = cv2.resize(self.img, (L.W // 4, L.H // 4), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), sigma * min(L.W, L.H) / 1080.0)
        big = cv2.resize(small, (L.W, L.H), interpolation=cv2.INTER_LINEAR)
        # screen blend: glow brightens dark surroundings but never bleaches coloured piles to white
        room = cv2.bitwise_not(self.img)                      # 255 - img
        add = cv2.multiply(big, room, scale=gain / 255.0)
        cv2.add(self.img, add, dst=self.img)

    def hook(self, markup, accent):
        L = self.L
        size = L.hook_size
        plain = re.sub(r"\{#[0-9a-fA-F]{6}\}|\{\}|\*", "", markup)
        longest = max(font(size).getlength(w) for w in plain.split() or [""]) + size * 0.2
        if longest > L.maxw:                                      # the longest word must fit in one line
            size = int(size * L.maxw / longest)
        t = text_image(markup, size, L.maxw, accent)
        while L.W > L.H and t.shape[0] > size * 5.3 and size > L.hook_size * .78:    # at most 4 lines in the side column
            size = int(size * .92)
            t = text_image(markup, size, L.maxw, accent)
        x = L.W // 2 if L.H > L.W else int(L.W * 0.119)            # landscape: in the left margin
        blit(self.img, t, x - t.shape[1] // 2, L.hook_y - t.shape[0] // 2)

    def counter(self, markup, accent):
        L = self.L
        if L.H <= L.W and "\n" not in markup:
            markup = re.sub(r":?\s+(?=[*{])", "\n", markup, count=1)
        rows = []
        for line in markup.split("\n"):                           # the number is big, its name small
            size = int(L.counter_size * (1.45 if "*" in line or "{" in line else 0.85))
            t = text_image(line, size, 99999, accent)
            if t.shape[1] > L.maxw:
                t = text_image(line, max(8, int(size * L.maxw / t.shape[1])), 99999, accent)
            rows.append(t)
        x = L.W // 2 if L.H > L.W else int(L.W * 0.881)            # landscape: in the right margin
        y = L.counter_y - sum(t.shape[0] for t in rows) // 2
        for t in rows:
            blit(self.img, t, x - t.shape[1] // 2, y)
            y += t.shape[0]

    def banner(self, markup, accent, age):
        """big centred text that pops in (scale overshoot) when the sim reaches its goal."""
        L = self.L
        k = min(1.0, age / 0.25)
        scale = 0.4 + 0.6 * k + 0.12 * np.sin(min(age, 0.5) / 0.5 * np.pi)
        size = int(min(L.W, L.H) * 0.075)
        room = int(min(L.W, L.H) * 0.9)
        t = text_image(markup, size, 99999, accent)
        if t.shape[1] > room:
            t = text_image(markup, int(size * room / t.shape[1]), 99999, accent)
        if scale != 1.0:
            t = cv2.resize(t, (max(1, int(t.shape[1] * scale)), max(1, int(t.shape[0] * scale))))
        blit(self.img, t, L.W // 2 - t.shape[1] // 2, L.cy - t.shape[0] // 2, alpha=min(1.0, age / 0.15))

    def corner(self, txt):
        L = self.L
        t = text_image(txt, int(L.counter_size * 0.6), 600)
        blit(self.img, t, int(30 * L.s), int(24 * L.s), alpha=0.75)

    def shatter(self, age, length):
        """transition: the last picture breaks like glass and the pieces fall away."""
        L = self.L
        if not getattr(self, "shards", None):
            r = np.random.default_rng(L.W + int(self.img[::97, ::97].sum()))
            div = cv2.Subdiv2D((-9, -9, L.W + 18, L.H + 18))
            hit = np.array([r.uniform(0.35, 0.65) * L.W, r.uniform(0.35, 0.65) * L.H])
            a, d = r.uniform(0, 6.28, 75), r.uniform(0.03, 1, 75) ** 1.3 * L.W * 0.62          # small pieces near the impact
            for x, y in np.stack([hit[0] + np.cos(a) * d, hit[1] + np.sin(a) * d], 1):
                div.insert((float(np.clip(x, 0, L.W)), float(np.clip(y, 0, L.H))))
            self.shards, pic = [], self.img.copy()
            for f in div.getVoronoiFacetList([])[0]:
                q = np.clip(f, [0, 0], [L.W, L.H]).astype(np.int32)
                x, y, w, h = cv2.boundingRect(q)
                x1, y1 = min(L.W, x + w), min(L.H, y + h)
                if x1 - x < 4 or y1 - y < 4:
                    continue
                m = np.zeros((y1 - y, x1 - x), np.uint8)
                cv2.fillPoly(m, [q - [x, y]], 255, cv2.LINE_AA)
                im = np.dstack([pic[y:y1, x:x1], m])
                cv2.polylines(im, [q - [x, y]], True, (215, 235, 255, 255), max(1, L.H // 700), cv2.LINE_AA)
                c = np.array([(x + x1) / 2, (y + y1) / 2])
                u = (c - hit) / L.H
                self.shards.append((im, c, u * r.uniform(1.2, 2.6) * L.H + [0, -0.25 * L.H], r.normal(0, 2.4), 1.5 * np.linalg.norm(u) * 0.08))
        np.copyto(self.img, self.bg)
        import props
        for im, c, v, w, wait in self.shards:
            t = max(0.0, age - wait)
            p = c + v * t + [0, 1.9 * L.H * t * t]
            if p[1] - im.shape[0] > L.H:
                continue
            k = max(0.35, 1 - 0.55 * t / length)
            q = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 0.99 else im
            self.sprite(props.spin(q, w * t), ((p[0] - L.cx) / L.s, (p[1] - L.cy) / L.s))

    def fade(self, k):
        if k < 1:
            np.multiply(self.img, max(0.0, k), out=self.img, casting="unsafe")
