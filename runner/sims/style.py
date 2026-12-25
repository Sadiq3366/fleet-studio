"""THE shared look of every professional 2D scene: layout, font, colours, glow, trails, ring flashes, text, thumbnail.

Change something here and every scene changes with it. Scenes never set positions, fonts or text sizes themselves.
World units: the arena is centred on (0, 0) and reaches from -400 to 400 (y points down).
"""
import cv2
import numpy as np

import draw
from draw import ONE, SHIFT, blit, hsv, hsv_arr  # noqa: F401  (scenes import the colours from here)

FPS = 60
ARENA = 400.0                                    # half height of the arena in world units
ARENA_SHARE = 0.84                               # arena height / screen height
MAX_LINES = 3
CHANNEL = ""                                     # watermark in the arena; empty = no name in the video
MARK_ALPHA = 0.20
MAX_WORDS = 10
WHITE, YELLOW = "#ffffff", "#FFD600"
RULE_TIME = 0.5                                  # seconds the rule is shown before a scene starts to move
HOLD = 1.0                                       # seconds after the climax
RES = {"1080p": 1, "1440p": 2, "4k": 2, "2160p": 2}     # never smaller than asked
BASE_H, BASE_CROP = 1080, 1040                   # what the simulations measure with: the same in every resolution
S1 = BASE_H * ARENA_SHARE / (2 * ARENA)


def setup(res="1080p"):
    """picture size for this process; 4k is drawn natively at 3840x2160. Everything in pixels is a multiple of K."""
    global K, W, H, S, CROP, X0, CX, CY, EDGE_X, SIDE, LEFT_X, RIGHT_X, RULE_SIZE, NUMBER_SIZE, LABEL_SIZE, MARK_SIZE, RES_NAME
    RES_NAME = str(res).lower() if str(res).lower() in RES else "1080p"
    K = RES[RES_NAME]
    W, H, CROP = 1920 * K, BASE_H * K, BASE_CROP * K         # CROP: the arena column; glow and trails are only computed here
    S = S1 * K                                               # pixels per world unit
    X0 = (W - CROP) // 2
    CX, CY = CROP / 2, H / 2
    EDGE_X = int((1920 - 1080 * ARENA_SHARE) / 2) * K        # where the arena begins
    SIDE = EDGE_X - 52 * K                                   # widest text in a side column
    LEFT_X, RIGHT_X = EDGE_X // 2 - 4 * K, W - EDGE_X // 2 + 4 * K
    RULE_SIZE, NUMBER_SIZE, LABEL_SIZE, MARK_SIZE = 74 * K, 168 * K, 54 * K, 30 * K


setup()
GW, GH = BASE_CROP // 4, BASE_H // 4                         # the glow is computed small
_x = np.minimum(np.arange(GW), np.arange(GW)[::-1])          # it fades out before the column ends: no edge
EDGE = np.repeat(np.repeat((np.clip(_x / 10, 0, 1) * 255).astype(np.uint8)[None, :, None], GH, 0), 3, 2)


def _bgr(c):
    return tuple(int(v) for v in c)


def text(txt, size, maxw, color=WHITE, stroke=None):
    """white (or coloured) bold text, centred lines, made smaller until it fits maxw"""
    draw.use_inter()
    longest = max(txt.replace("\n", " ").split() or [""], key=len)
    while size > 20 and draw.font(size).getlength(longest) > maxw - size * 0.2:
        size -= 2
    return draw.text_image("{" + color.lower() + "}" + txt + "{}", size, maxw, stroke=stroke)


_LIGHT, _RULES = {}, {}


def put(dst, t, x, y, scale=1.0):
    """text on the black side columns: only light is added, much faster than blending"""
    if id(t) not in _LIGHT:
        if len(_LIGHT) > 400:
            _LIGHT.clear()
        _LIGHT[id(t)] = (t, (t[..., :3].astype(np.uint16) * t[..., 3:] // 255).astype(np.uint8))
    im = _LIGHT[id(t)][1]
    if scale != 1.0:
        im = cv2.resize(im, (int(im.shape[1] * scale), int(im.shape[0] * scale)), interpolation=cv2.INTER_LINEAR)
    x, y = int(round(x)), int(round(y))
    x0, y0, x1, y1 = max(0, x), max(0, y), min(dst.shape[1], x + im.shape[1]), min(dst.shape[0], y + im.shape[0])
    if x1 > x0 and y1 > y0:
        reg = dst[y0:y1, x0:x1]
        cv2.add(reg, im[y0 - y:y1 - y, x0 - x:x1 - x], dst=reg)


def rule_text(rule, width=None, biggest=None):
    key = (rule, width, biggest, K)
    if key not in _RULES:
        _RULES[key] = _rule_text(rule, width, biggest)
    return _RULES[key]


def _rule_text(rule, width, biggest):
    """the rule in at most 3 lines, broken where the text can be biggest"""
    from itertools import combinations
    draw.use_inter()
    f, words = draw.font(100), rule.split()
    best = None
    for k in range(min(MAX_LINES, len(words))):
        for cut in combinations(range(1, len(words)), k):
            c = (0, *cut, len(words))
            lines = [" ".join(words[a:b]) for a, b in zip(c, c[1:])]
            wide = max(f.getlength(q) for q in lines)
            if best is None or wide < best[0] - 1:
                best = (wide, lines)
    size = min(biggest or RULE_SIZE, int(100 * ((width or SIDE) - 14 * K) / best[0]))
    return draw.text_image("{#ffffff}" + "{}\n{#ffffff}".join(best[1]) + "{}", size, 99999)


def vertical(arena, rule, label, number):
    """the same scene as a Short, 1080x1920 (4k: 2160x3840): rule on top, arena in the middle, counter below"""
    im = np.zeros((1920 * K, 1080 * K, 3), np.uint8)
    x = (1080 * K - CROP) // 2
    im[400 * K:400 * K + H, x:x + CROP] = arena
    for t, y in ((rule_text(rule, 960 * K, 92 * K), 300), (text(label, 64 * K, 900 * K), 1500), (text(number, 190 * K, 900 * K), 1620)):
        put(im, t, 540 * K - t.shape[1] / 2, y * K - t.shape[0] / 2)
    return im


class Stage:
    def __init__(self, watermark=""):
        self.full = np.zeros((H, W, 3), np.uint8)
        self.img = self.full[:, X0:X0 + CROP]                         # a view: drawing here is drawing in the picture
        self.trail = np.zeros((H, CROP, 3), np.uint8)
        self.watermark = watermark
        self.flashes = []
        self.last, self.pulse = None, 0.0
        self.calm = 0.0                                               # 0 = few objects, 1 = more than 300: less light, fewer flashes

    # ------------------------------------------------ coordinates
    @staticmethod
    def P(p):
        return int(round((CX + p[0] * S) * ONE)), int(round((CY + p[1] * S) * ONE))

    @staticmethod
    def P1(p):
        """the same point in the measuring grid (BASE_H x BASE_CROP)"""
        return int(round((BASE_CROP / 2 + p[0] * S1) * ONE)), int(round((BASE_H / 2 + p[1] * S1) * ONE))

    @staticmethod
    def Ps(pts):
        return np.round((np.asarray(pts, float) * S + (CX, CY)) * ONE).astype(np.int32).reshape(-1, 1, 2)

    # ------------------------------------------------ one frame: begin, shapes ..., glow, ui
    def begin(self, trail=0.80):
        self.full[:] = 0                                              # pure black
        cv2.convertScaleAbs(self.trail, dst=self.trail, alpha=trail, beta=-1.0 if trail else 0)
        np.copyto(self.img, self.trail)

    def disc(self, p, r, col, thick=-1, on=None):
        t = -1 if thick < 0 else max(1, int(round(thick * S)))
        cv2.circle(self.img if on is None else on, self.P(p), max(1, int(round(r * S * ONE))), _bgr(col), t, cv2.LINE_AA, SHIFT)

    def balls(self, X, R, COL, trail=0.55):
        """glossy discs with a thin dark gap between neighbours, so a full arena still reads as single balls"""
        n = len(R)
        if not n:
            return
        self.calm = float(np.clip((n - 200) / 100, 0, 1))
        P = np.round((np.asarray(X) * S + (CX, CY)) * ONE).astype(int).tolist()
        rr = np.asarray(R) * S
        gap = np.clip(rr * 0.07, 0.35 * K, 1.6 * K)
        r16 = np.round((rr - gap) * ONE).astype(int).tolist()
        cols = np.asarray(COL).tolist()
        if trail:
            dim = (np.asarray(COL) * trail).astype(np.uint8).tolist()
            t16 = np.round(rr * 0.86 * ONE).astype(int).tolist()
            for k in range(n):
                cv2.circle(self.trail, P[k], t16[k], dim[k], -1, cv2.LINE_AA, SHIFT)
        img = self.img
        for k in range(n):
            cv2.circle(img, P[k], r16[k], cols[k], -1, cv2.LINE_AA, SHIFT)
        lit = (np.asarray(COL, int) * 45 // 100 + 140).tolist()       # soft highlight
        o16 = np.round(rr * 0.30 * ONE).astype(int).tolist()
        h16 = np.round(rr * 0.26 * ONE).astype(int).tolist()
        for k in range(n):
            if r16[k] > 5 * K * ONE:
                cv2.circle(img, (P[k][0] - o16[k], P[k][1] - o16[k]), h16[k], lit[k], -1, cv2.LINE_AA, SHIFT)

    def outline(self, pts, col, thick=5):
        cv2.polylines(self.img, [self.Ps(pts)], True, _bgr(col), max(1, int(round(thick * S))), cv2.LINE_AA, SHIFT)

    def arc(self, R, a0, a1, col, thick=5):
        n = max(8, int(abs(a1 - a0) * 28))
        a = np.linspace(a0, a1, n)
        cv2.polylines(self.img, [self.Ps(np.stack([np.cos(a), np.sin(a)], 1) * R)], False, _bgr(col),
                      max(1, int(round(thick * S))), cv2.LINE_AA, SHIFT)

    def flash(self, p, r, col, size=34, life=0.28):
        """small ring that grows and fades: every split and every break"""
        if len(self.flashes) < 40 - 34 * self.calm:
            self.flashes.append([np.array(p, float), float(r), np.asarray(col, float), size, life, 0.0])

    def draw_flashes(self, dt):
        for f in self.flashes:
            f[5] += dt
            u = f[5] / f[4]
            if u < 1:
                self.disc(f[0], f[1] + f[3] * (1 - (1 - u) ** 2), (f[2] * 0.55 + 115) * (1 - u) * (1 - .45 * self.calm), thick=4.5 * (1 - u) + 0.8)
        self.flashes = [f for f in self.flashes if f[5] < f[4]]

    def glow(self, gain=0.75):
        """soft neon light: a tight and a wide blur, screen-blended so colours never bleach to white"""
        gain *= 1 - .72 * self.calm
        q = cv2.resize(self.img, (GW, GH), interpolation=cv2.INTER_AREA)
        a = cv2.GaussianBlur(q, (0, 0), 2.2)
        b = cv2.GaussianBlur(cv2.resize(q, (GW // 2, GH // 2), interpolation=cv2.INTER_AREA), (0, 0), 3.6)
        g = cv2.addWeighted(a, 0.62, cv2.resize(b, (GW, GH), interpolation=cv2.INTER_LINEAR), 0.55, 0)
        g = cv2.resize(cv2.multiply(g, EDGE, scale=1 / 255), (CROP, H), interpolation=cv2.INTER_LINEAR)
        self.img[:] = cv2.add(self.img, cv2.multiply(g, cv2.bitwise_not(self.img), scale=gain / 255.0))

    def ui(self, rule, label, number, dt):
        if number != self.last:
            self.pulse, self.last = 1.0 if self.last is not None else 0.0, number
        self.pulse = max(0.0, self.pulse - 7 * dt)
        if self.watermark:
            t = text(self.watermark, MARK_SIZE, 600 * K)
            blit(self.full, t, W / 2 - t.shape[1] / 2, CY + 250 * S - t.shape[0] / 2, alpha=MARK_ALPHA)
        t = rule_text(rule)
        put(self.full, t, LEFT_X - t.shape[1] / 2, H / 2 - t.shape[0] / 2)
        n = NUMBER_SIZE
        num = text(number, n, SIDE)
        lab = text(label, LABEL_SIZE, SIDE)
        k = 1 + 0.07 * self.pulse
        put(self.full, num, RIGHT_X - num.shape[1] * k / 2, H / 2 + 28 * K - num.shape[0] * k / 2, scale=k)
        put(self.full, lab, RIGHT_X - lab.shape[1] / 2, H / 2 - 82 * K - lab.shape[0] / 2)

    def fade(self, k):
        if k < 1:
            cv2.convertScaleAbs(self.full, dst=self.full, alpha=max(0.0, k))


def check_rule(rule):
    if len(rule.split()) > MAX_WORDS:
        raise ValueError(f"rule is longer than {MAX_WORDS} words: {rule!r}")
    return rule


def _big(txt, size, maxw, color):
    t = text(txt, size, 99999, color, stroke=max(8, size // 9))
    while t.shape[1] > maxw:
        size -= 6
        t = text(txt, size, 99999, color, stroke=max(8, size // 9))
    on = np.nonzero(t[..., 3].max(1))[0]
    return t[on[0]:on[-1] + 1]


def thumbnail(start, climax, before, after, out):
    """1280x720 PNG. start / climax = real arena pictures (RGB, H x CROP) of one scene; before / after = its real numbers."""
    w, h = 640, 720
    pics = []
    for im in (start, climax):
        ih, iw = im.shape[:2]
        cw = int(ih * 0.90 * w / h)
        y = int(ih * 0.05)
        pics.append(cv2.resize(im[y:ih - y, (iw - cw) // 2:(iw + cw) // 2], (w, h), interpolation=cv2.INTER_AREA))
    pic = np.hstack(pics)
    a, b = _big(before, 150, 560, WHITE), _big(after, 300, 606, YELLOW)
    blit(pic, a, w // 2 - a.shape[1] // 2, h // 2 - a.shape[0] // 2)
    blit(pic, b, w + w // 2 - b.shape[1] // 2, h // 2 - b.shape[0] // 2)
    pic[:, w - 2:w + 2] = 255
    cv2.imwrite(out, cv2.cvtColor(pic, cv2.COLOR_RGB2BGR))
    return out


def panels(pics, words, out, seed=0):
    """1280x720 thumbnail from rounds of one scene: 2 or 3 close-ups side by side, the setting on top, arrows in between"""
    pick = [0, len(pics) - 1] if len(pics) < 3 or seed % 3 == 0 else [0, len(pics) // 2, len(pics) - 1]
    n, w0 = len(pick), 1280 // len(pick)
    im = np.zeros((720, 1280, 3), np.uint8)
    hot = [(255, 255, 255), (255, 214, 0), (255, 60, 40)] if n == 3 else [(255, 255, 255), (255, 214, 0)]
    for i, k in enumerate(pick):
        p = pics[k]
        h, w = p.shape[:2]
        ch = int(h * .90)
        cw = min(w, int(ch * w0 / 590))
        ch = int(cw * 590 / w0)
        y = (h - ch) // 2
        a = cv2.resize(p[y:y + ch, (w - cw) // 2:(w + cw) // 2], (w0, 590), interpolation=cv2.INTER_AREA)
        im[130:, i * w0:(i + 1) * w0] = np.clip(a.astype(np.float32) * 1.15, 0, 255).astype(np.uint8)
        t = _big(words[k], 104, w0 - 34, "#%02x%02x%02x" % hot[i])
        blit(im, t, i * w0 + w0 // 2 - t.shape[1] // 2, 66 - t.shape[0] // 2)
    for i in range(1, n):
        x = i * w0
        im[:, x - 4:x + 4] = 255
        c, e = np.array([(x - 62, 395), (x + 14, 395), (x + 14, 360), (x + 70, 415), (x + 14, 470), (x + 14, 435), (x - 62, 435)], np.int32), hot[i]
        cv2.fillPoly(im, [c], e, cv2.LINE_AA)
        cv2.polylines(im, [c], True, (0, 0, 0), 6, cv2.LINE_AA)
    cv2.imwrite(out, cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
    return out
