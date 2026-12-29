"""The picture of a challenge video: arena, neon light, quiz panel. 16:9 (panel left, arena right) and 9:16 (arena in the middle).

Everything is measured in 1080p pixels and multiplied by K (4k: K = 2)."""
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw

import draw
import quiz

SHIFT, ONE = 4, 16
WHITE, YELLOW, RED, GREEN, GREY = (255, 255, 255), (255, 214, 10), (255, 70, 70), (60, 230, 120), (140, 146, 158)
LEVELS = {"EASY": GREEN, "MEDIUM": YELLOW, "HARD": (255, 140, 40), "BOSS": RED}
_T = {}


# ---------------------------------------------------------------- the style of a whole video
GROUND = {"black": ((0, 0, 0), (0, 0, 0)), "navy": ((10, 18, 48), (3, 6, 20)), "plum": ((38, 12, 48), (12, 3, 20)), "forest": ((8, 38, 28), (2, 13, 11)), "wine": ((50, 10, 24), (18, 3, 9)), "slate": ((34, 40, 50), (11, 13, 18)),
          "teal": ((4, 44, 50), (1, 14, 19)), "cocoa": ((46, 28, 18), (16, 9, 6)), "indigo": ((26, 20, 70), (8, 6, 28)), "olive": ((36, 38, 12), (12, 13, 4)), "rust": ((56, 24, 10), (19, 7, 4))}
TEXTURE = ("plain", "dots", "grid", "lines", "stars", "rays", "waves")
FINISH = ("glossy", "flat", "ring", "bead", "bright")
ACCENT = {"gold": (255, 214, 10), "mint": (90, 255, 190), "sky": (90, 200, 255), "pink": (255, 120, 190), "orange": (255, 150, 50), "lime": (190, 255, 70), "white": (255, 255, 255)}


def ground(name, texture, w, h, K):
    """the picture behind everything: dark, a light middle, a quiet texture"""
    a, b = (np.array(c, np.float32) for c in GROUND[name])
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    x, y = (x - w / 2) / K, (y - h / 2) / K
    r = np.clip(np.hypot(x / 1050, y / 700), 0, 1)[..., None]
    im = a * (1 - r) + b * r
    if name == "black" or texture == "plain":
        return np.round(im).astype(np.uint8)
    if texture == "dots":
        t = np.hypot((x + 20) % 40 - 20, (y + 20) % 40 - 20) < 2.2
    elif texture == "grid":
        t = (x % 60 < 1.6) | (y % 60 < 1.6)
    elif texture == "lines":
        t = (x + y) % 34 < 2
    elif texture == "rays":
        t = np.floor(np.arctan2(y, x) * 14 / math.pi + 50) % 2 > 0
    elif texture == "waves":
        t = (y + 12 * np.sin(x / 60)) % 42 < 2
    else:
        rng, t = np.random.default_rng(5), np.zeros((h, w), np.uint8)
        for px, py, s in zip(rng.integers(0, w, 260), rng.integers(0, h, 260), rng.uniform(.6, 2.0, 260)):
            cv2.circle(t, (int(px), int(py)), max(1, int(s * K)), 255, -1, cv2.LINE_AA)
        t = t > 90
    k = {"rays": .20, "stars": 2.2}.get(texture, .75)
    return np.clip(np.round(im + (a * k + (4 if texture != "rays" else 0)) * t[..., None]), 0, 110).astype(np.uint8)


def words(txt, size, color=WHITE, accent=RED, width=None, center=False, stroke=0):
    """RGBA picture of bold text, *word* in the accent colour, broken into lines that fit width"""
    key = (txt, size, color, accent, width, center, stroke)
    if key in _T:
        return _T[key]
    if len(_T) > 500:
        _T.clear()
    draw.use_inter()
    f = draw.font(size)
    toks, on = [], False
    for part in txt.split("*"):
        toks += [(w, accent if on else color) for w in part.split()]
        on = not on
    space = f.getlength(" ")
    lines, x = [[]], 0
    for w, c in toks:
        n = f.getlength(w)
        if lines[-1] and width and x + n > width:
            last = lines[-1].pop() if w in ",.!?:" and len(lines[-1]) > 1 else None       # a full stop never starts a line
            lines.append([])
            x = 0
            if last:
                lines[-1].append((last[0], last[1], 0, last[3]))
                x = last[3] + space
        lines[-1].append((w, c, x, n))
        x += n + space
    W = int(max(q[-1][2] + q[-1][3] for q in lines)) + 2 * stroke + 6
    lh = int(size * 1.16)
    im = Image.new("RGBA", (W, lh * len(lines) + int(size * .25) + 2 * stroke), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    for j, q in enumerate(lines):
        off = (W - q[-1][2] - q[-1][3]) / 2 if center else stroke + 1
        for w, c, x, _ in q:
            if w in ",.!?:" and x:
                x -= space
            d.text((off + x, j * lh + stroke), w, font=f, fill=(*c, 255), stroke_width=stroke, stroke_fill=(0, 0, 0, 255))
    _T[key] = np.array(im)
    return _T[key]


def fit(txt, size, width, **k):
    """one line, smaller until it fits"""
    while size > 14 and words(txt, size, **k).shape[1] > width:
        size = int(size * .93)
    return words(txt, size, **k)


def put(dst, im, x, y, alpha=1.0):
    """RGBA picture on RGB, x y = left top"""
    x, y = int(round(x)), int(round(y))
    x0, y0, x1, y1 = max(0, x), max(0, y), min(dst.shape[1], x + im.shape[1]), min(dst.shape[0], y + im.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    q = im[y0 - y:y1 - y, x0 - x:x1 - x]
    a = cv2.merge([cv2.convertScaleAbs(q[..., 3], alpha=alpha)] * 3)
    reg = dst[y0:y1, x0:x1]
    reg[:] = cv2.add(cv2.multiply(reg, cv2.bitwise_not(a), scale=1 / 255), cv2.multiply(q[..., :3], a, scale=1 / 255))


def middle(dst, im, x, y, alpha=1.0):
    put(dst, im, x - im.shape[1] / 2, y - im.shape[0] / 2, alpha)


def zoom(im, k):
    return im if abs(k - 1) < .01 else cv2.resize(im, (max(1, int(im.shape[1] * k)), max(1, int(im.shape[0] * k))), interpolation=cv2.INTER_LINEAR)


def bgr(c, k=1.0):
    return tuple(int(min(255, max(0, v * k))) for v in c)


def rounded(im, x0, y0, x1, y1, r, col, thick=-1):
    x0, y0, x1, y1, r = (int(v) for v in (x0, y0, x1, y1, r))
    if thick < 0:
        cv2.rectangle(im, (x0 + r, y0), (x1 - r, y1), col, -1)
        cv2.rectangle(im, (x0, y0 + r), (x1, y1 - r), col, -1)
        for a, b in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)):
            cv2.circle(im, (a, b), r, col, -1, cv2.LINE_AA)
        return
    for a, b in (((x0 + r, y0), (x1 - r, y0)), ((x0 + r, y1), (x1 - r, y1)), ((x0, y0 + r), (x0, y1 - r)), ((x1, y0 + r), (x1, y1 - r))):
        cv2.line(im, a, b, col, thick, cv2.LINE_AA)
    for a, b, q in ((x0 + r, y0 + r, 180), (x1 - r, y0 + r, 270), (x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90)):
        cv2.ellipse(im, (a, b), (r, r), q, 0, 90, col, thick, cv2.LINE_AA)


def badge(im, res="4K", fps=60):
    """1280x720 thumbnail, RGB: the yellow sign bottom left. Only what is true for the video"""
    a, b = words(res, 46, YELLOW), words(f"{fps} FPS", 46, (12, 12, 16)) if fps else None
    w = a.shape[1] + 34 + (b.shape[1] + 30 if b is not None else 0)
    x, y, h = 34, 632, 64
    rounded(im, x - 4, y - 4, x + w + 4, y + h + 4, 18, (20, 20, 24))
    rounded(im, x, y, x + w, y + h, 15, YELLOW)
    rounded(im, x + 7, y + 7, x + a.shape[1] + 27, y + h - 7, 11, (12, 12, 16))
    middle(im, a, x + 17 + a.shape[1] / 2, y + h / 2)
    if b is not None:
        middle(im, b, x + a.shape[1] + 42 + b.shape[1] / 2, y + h / 2)


class Board:
    """draws arena things in world units; tall = 9:16"""
    def __init__(self, K=1, tall=False, reach=600):
        self.K, self.tall = K, tall
        self.W, self.H = (1080 * K, 1920 * K) if tall else (1920 * K, 1080 * K)
        self.S = K * (min(1.0, 505 / reach) if tall else 1.0)
        self.cx, self.cy = (540 * K, 880 * K) if tall else (1258 * K, 540 * K)
        self.full = np.zeros((self.H, self.W, 3), np.uint8)
        a, b = (0, self.W) if tall else (610 * K, self.W)
        c, d = (int(self.cy - 540 * self.S), int(self.cy + 540 * self.S)) if tall else (0, self.H)
        self.box = (a, c // 8 * 8, b, min(self.H, (d + 7) // 8 * 8))
        x0, y0, x1, y1 = self.box
        self.img = self.full[y0:y1, x0:x1]
        self.ox, self.oy = self.cx - x0, self.cy - y0
        self.trail = np.zeros_like(self.img)
        self.trails = False
        self.back, self.backq, self.finish, self.accent, self.side = None, None, "glossy", YELLOW, "left"

    def dress(self, st):
        """style of the video: {ground, texture, finish, accent, side}; side = where the words are"""
        if not st:
            return self
        K = self.K
        self.finish, self.accent, self.side = st["finish"], ACCENT[st["accent"]], st["side"] if not self.tall else "left"
        if self.side == "right":
            self.cx = self.W - self.cx
            a, _, b, _ = self.box
            self.box = (0, self.box[1], self.W - a, self.box[3])
            x0, y0, x1, y1 = self.box
            self.img = self.full[y0:y1, x0:x1]
            self.ox = self.cx - x0
            self.trail = np.zeros_like(self.img)
        if st["ground"] != "black":
            self.back = ground(st["ground"], st["texture"], self.W, self.H, K)
            x0, y0, x1, y1 = self.box
            self.behind = np.ascontiguousarray(self.back[y0:y1, x0:x1])
            h, w = self.img.shape[:2]
            self.backq = cv2.resize(self.behind, (w // (4 * K), h // (4 * K)), interpolation=cv2.INTER_AREA)
        return self

    def clear(self):
        if self.back is None:
            self.full[:] = 0
        else:
            np.copyto(self.full, self.back)

    def P(self, x):
        return np.round((np.asarray(x, float) * self.S + (self.ox, self.oy)) * ONE).astype(np.int32)

    def lens(self, z=1.0, x=0.0, y=0.0):
        """camera: z times closer, looking at the place x, y (arena units)"""
        if not hasattr(self, "S0"):
            self.S0, self.o0 = self.S, (self.ox, self.oy)
        self.S = self.S0 * z
        self.ox, self.oy = self.o0[0] - x * self.S * (1 - 1 / z), self.o0[1] - y * self.S * (1 - 1 / z)

    def begin(self, trails=False):
        self.clear()
        if trails:
            cv2.convertScaleAbs(self.trail, dst=self.trail, alpha=.80, beta=-1)
            np.copyto(self.img, self.trail) if self.back is None else cv2.max(self.img, self.trail, dst=self.img)
        elif self.trails:
            self.trail[:] = 0
        self.trails = trails

    def balls(self, X, r, C, shine=True):
        n = len(X)
        if not n:
            return
        P = self.P(X).tolist()
        r = np.broadcast_to(np.asarray(r, float), n) * self.S
        gap = np.clip(r * .07, .3 * self.K, 1.4 * self.K)
        R = np.round((r - gap) * ONE).astype(int).tolist()
        C = np.asarray(C)
        L = C.astype(int).tolist()
        im = self.img
        if self.trails:
            D = (C * .5).astype(int).tolist()
            for p, q, c in zip(P, R, D):
                cv2.circle(self.trail, p, q, c, -1, cv2.LINE_AA, SHIFT)
        look = self.finish if shine and R[0] > 3.4 * self.K * ONE else "flat"
        if look == "ring" and np.median(R) < 11 * self.K * ONE:       # hollow little balls look thin and dark
            look = "bright" if np.median(R) > 6 * self.K * ONE else "flat"
        for p, q, c in zip(P, R, L):
            cv2.circle(im, p, q, c, -1, cv2.LINE_AA, SHIFT)
        if look == "ring":                                   # a coloured ring with a dark heart
            for p, q, c in zip(P, R, (C * .22).astype(int).tolist()):
                cv2.circle(im, p, int(q * .62), c, -1, cv2.LINE_AA, SHIFT)
            return
        if look == "bead":                                   # a bright dot in the middle
            for p, q, c in zip(P, R, (C * .25 + 185).astype(int).tolist()):
                cv2.circle(im, p, int(q * .38), c, -1, cv2.LINE_AA, SHIFT)
            return
        if look == "bright":                                 # light heart, coloured edge
            for p, q, c in zip(P, R, (C * .62 + 95).clip(0, 255).astype(int).tolist()):
                cv2.circle(im, p, int(q * .74), c, -1, cv2.LINE_AA, SHIFT)
            return
        shine = shine and self.finish == "glossy"
        if shine and R[0] > 5 * self.K * ONE:
            H = (C * .45 + 140).astype(int).tolist()
            for p, q, c in zip(P, R, H):
                cv2.circle(im, (p[0] - q // 3, p[1] - q // 3), q // 4, c, -1, cv2.LINE_AA, SHIFT)

    def line(self, pts, col, w, closed=False):
        cv2.polylines(self.img, [self.P(pts).reshape(-1, 1, 2)], closed, bgr(col), max(1, int(round(w * self.S))), cv2.LINE_AA, SHIFT)

    def wall(self, pts, col, w=6):
        c = np.asarray(pts).mean(0)
        q = np.asarray(pts) - c
        self.line(c + q * (1 + w * .5 / np.abs(q).max()), col, w, True)

    def segs(self, S, solid, col):
        """a machine: light beams, or solid steel in a colour"""
        if not len(S) or S[0][1] < -1500:
            return
        P = self.P(S[:, :4].reshape(-1, 2)).reshape(-1, 4).tolist()
        for k, w, c in (((1.0, 0, np.asarray(col) * .55), (.36, 0, np.asarray(col) * .5 + 128)) if solid else ((2.6, 0, np.asarray(col) * .35), (1.5, 0, col), (.5, 0, (255, 235, 230)))):
            for p, q in zip(P, S[:, 4]):
                cv2.line(self.img, p[:2], p[2:], bgr(c), max(1, int(round(2 * q * k * self.S))), cv2.LINE_AA, SHIFT)

    def glow(self, k=.8):
        if k <= .02:
            return
        h, w = self.img.shape[:2]
        q = cv2.resize(self.img, (w // (4 * self.K), h // (4 * self.K)), interpolation=cv2.INTER_AREA)
        if self.backq is not None:                           # only things shine, not the ground
            q = cv2.subtract(q, self.backq)
        g = cv2.addWeighted(cv2.GaussianBlur(q, (0, 0), 2.4), .6, cv2.GaussianBlur(q, (0, 0), 8), .6, 0)
        g = cv2.resize(g, (w, h), interpolation=cv2.INTER_LINEAR)
        self.img[:] = cv2.add(self.img, cv2.multiply(g, cv2.bitwise_not(self.img), scale=k / 255))

    def paste(self, im, mask, x0, y0, alpha=1.0):
        """a picture (RGB, already in pixels) into the arena; mask 0..255"""
        p = self.P((x0, y0)) / ONE
        put(self.img, np.dstack([im, mask]), p[0], p[1], alpha)

    def sprite(self, im, x, size, angle=0.0, alpha=1.0):
        """RGBA picture, turned, middle at x"""
        k = size * self.S / im.shape[0]
        M = cv2.getRotationMatrix2D((im.shape[1] / 2, im.shape[0] / 2), -math.degrees(angle), k)
        n = int(math.ceil(size * self.S * 1.42)) | 1
        p = self.P(x) / ONE
        fx, fy = p - np.floor(p)
        M[:, 2] += (n / 2 - im.shape[1] / 2 + fx, n / 2 - im.shape[0] / 2 + fy)
        q = cv2.warpAffine(im, M, (n, n), flags=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
        put(self.img, q, math.floor(p[0]) - n / 2 + .5, math.floor(p[1]) - n / 2 + .5, alpha)

    # ------------------------------------------------ the panel
    def panel(self, h):
        """h: level, of, grade, points, rule, label, number, pulse, ask, options [code], names, letters, right (index or None), age (s since the reveal), solved [codes], fill 0..1"""
        K, f = self.K, self.full
        if self.tall:
            return self.panel_tall(h)
        x, w = (58 if self.side == "left" else 1342) * K, 520 * K
        col = LEVELS[h["grade"]]
        chip = words(f"LEVEL {h['level']}/{h['of']}" if not h.get("plain") else f"{h['level']} / {h['of']}", 28 * K, WHITE if not h.get("plain") else GREY)
        put(f, chip, x, 52 * K)
        if not h.get("plain"):
            g = words(h["grade"], 24 * K, (10, 10, 14))
            gx = x + chip.shape[1] + 18 * K
            rounded(f, gx, 52 * K, gx + g.shape[1] + 26 * K, 88 * K, 16 * K, bgr(col))
            put(f, g, gx + 13 * K, 55 * K)
        size = 50
        hot = RED if self.accent == YELLOW else self.accent
        r = words(h["rule"], size * K, width=w, accent=hot)
        while r.shape[0] > 190 * K:
            size -= 3
            r = words(h["rule"], size * K, width=w, accent=hot)
        put(f, r, x, 118 * K)
        y = 330
        if h.get("number") is not None:
            put(f, words(h["label"], 26 * K, GREY), x, y * K)
            n = fit(h["number"], 96 * K, w, color=self.accent)
            put(f, zoom(n, 1 + .05 * h.get("pulse", 0)), x, (y + 28) * K)
        y = 490
        done = h.get("right") is not None and h.get("age", -1) >= 0
        if h.get("options"):
            t = words(h["ask"], 34 * K) if not done else fit(f"IT'S *{h['names'][h['right']].upper()}!*", 40 * K, w, accent=GREEN)
            put(f, t, x, y * K)
            for i, (c, nm) in enumerate(zip(h["options"], h["names"])):
                y0 = (y + 60 + i * 112) * K
                win = done and i == h["right"]
                a = 1.0 if not done or win else .28
                rounded(f, x, y0, x + w, y0 + 100 * K, 20 * K, bgr((34, 37, 46) if not win else (22, 84, 48)))
                if win:
                    rounded(f, x, y0, x + w, y0 + 100 * K, 20 * K, GREEN, 5 * K)
                cv2.circle(f, (x + 46 * K, y0 + 50 * K), 27 * K, bgr(YELLOW if not win else GREEN, a), -1, cv2.LINE_AA)
                middle(f, words("ABC"[i], 34 * K, (12, 12, 16)), x + 47 * K, y0 + 53 * K)
                ic = quiz.icon(c, 80 * K)
                put(f, ic, x + 92 * K, y0 + 10 * K, a)
                n = fit(nm, 36 * K, w - 200 * K)
                put(f, n, x + 190 * K, y0 + 53 * K - n.shape[0] / 2, a)
        elif h.get("side"):
            h["side"](self, x, y * K, w)
        if h.get("fill") is not None and not done:
            y1 = 898 * K
            rounded(f, x, y1, x + w, y1 + 14 * K, 7 * K, (34, 37, 46))
            q = max(14 * K, w * min(1, h["fill"]))
            rounded(f, x, y1, x + q, y1 + 14 * K, 7 * K, bgr(col if not h.get("plain") else self.accent))
            if h.get("options"):                             # who guesses early gets more
                n = h["bonus"]
                put(f, words(f"GUESS NOW: *+{n} {'POINTS' if n > 1 else 'POINT'}*", 26 * K, WHITE, GREEN if n == 3 else YELLOW if n == 2 else RED), x, y1 + 20 * K)
        s = h.get("solved") or []
        if h["of"] > 1 and not h.get("plain"):
            m = 10
            m = max(10, -(-h["of"] // 2)) if h["of"] > 10 else 10
            d = min(46, int(520 / m))
            for i in range(h["of"]):
                cx, cy = x + (i % m * d + d // 2) * K, (1000 if h["of"] <= m else 982) * K + i // m * 40 * K
                if i < len(s):
                    middle(f, quiz.icon(s[i], min(36, d - 6) * K), cx, cy)
                else:
                    cv2.circle(f, (cx, cy), 7 * K, (62, 66, 78), -1, cv2.LINE_AA)

    def panel_tall(self, h):
        K, f = self.K, self.full
        size = 66
        r = words(h["rule"], size * K, width=960 * K, center=True)
        while r.shape[0] > 170 * K:
            size -= 4
            r = words(h["rule"], size * K, width=960 * K, center=True)
        middle(f, r, 540 * K, 250 * K)
        done = h.get("right") is not None and h.get("age", -1) >= 0
        y = 1455
        if h.get("number") is not None:
            middle(f, zoom(fit(h["number"], 110 * K, 900 * K, color=self.accent), 1 + .05 * h.get("pulse", 0)), 540 * K, y * K)
        if h.get("options"):
            t = words(h["ask"], 48 * K) if not done else fit(f"IT'S *{h['names'][h['right']].upper()}!*", 60 * K, 900 * K, accent=GREEN)
            middle(f, t, 540 * K, (y + 92) * K)
            for i, c in enumerate(h["options"]):
                win = done and i == h["right"]
                a = 1.0 if not done or win else .25
                x0 = (120 + i * 290) * K
                rounded(f, x0, (y + 132) * K, x0 + 260 * K, (y + 312) * K, 26 * K, bgr((34, 37, 46) if not win else (22, 84, 48)))
                if win:
                    rounded(f, x0, (y + 132) * K, x0 + 260 * K, (y + 312) * K, 26 * K, GREEN, 6 * K)
                middle(f, quiz.icon(c, 130 * K), x0 + 130 * K, (y + 222) * K, a)
                cv2.circle(f, (x0 + 32 * K, (y + 164) * K), 24 * K, bgr(YELLOW, a), -1, cv2.LINE_AA)
                middle(f, words("ABC"[i], 30 * K, (12, 12, 16)), x0 + 33 * K, (y + 167) * K)
        elif h.get("side"):
            h["side"](self, 90 * K, 1500 * K, 900 * K)

    def fade(self, k):
        if k < 1:
            cv2.convertScaleAbs(self.full, dst=self.full, alpha=max(0.0, k))
