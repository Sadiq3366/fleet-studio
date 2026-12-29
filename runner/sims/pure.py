"""Satisfying simulations without a quiz: one thing becomes thousands.
    fill     1 ball splits until thousands of balls fill a shape (star, fish, crown ...) and show a colour pattern
    swap     a mixed colour wheel is sorted, swap by swap
    cells    1 cell divides until the dish is full
    shatter  a glass disc breaks into more and more shards
    spiral   dots on many rings fall out of step and meet again
    ripple   drops make waves in a field of dots
    grow     every bounce makes the ball bigger until it fills the room
    strings  every bounce ties a string
    escape   a ball breaks out of turning rings
Every scene is a job: {"format": "pure", "machine": "fill:laser", "shape", "seed", "sim", "speed", "balls", "code"}"""
import math
import random

import cv2
import numpy as np

import board as B
import build
import swarm
from scenes2 import Build, Scene, ease
from swarm import FPS, Arena

TAU = 2 * math.pi
HOLD = 2.4


# ---------------------------------------------------------------- shapes to fill
def _fit(p, w=1080, h=930):
    p = np.asarray(p, float)
    a, b = p.min(0), p.max(0)
    return (p - (a + b) / 2) * min(w / (b[0] - a[0]), h / (b[1] - a[1]))


def _union(*parts):
    """outline of several polygons laid over each other"""
    im = np.zeros((1200, 1200), np.uint8)
    for q in parts:
        cv2.fillPoly(im, [np.round(np.asarray(q, float) * 5 + 600).astype(np.int32)], 255)
    im = (cv2.GaussianBlur(im, (0, 0), 9) > 127).astype(np.uint8)
    c = max(cv2.findContours(im, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)[:, 0]
    k = max(1, len(c) // 260)
    return _fit(c[::k])


def _oval(x, y, a, b=None, n=80, turn=0.0):
    t = np.arange(n) * TAU / n
    p = np.stack([a * np.cos(t), (b or a) * np.sin(t)], 1)
    c, s = math.cos(turn), math.sin(turn)
    return p @ np.array([[c, s], [-s, c]]) + (x, y)


def _burst(n, a, b, turn=-math.pi / 2):
    t = turn + np.arange(2 * n) * math.pi / n
    r = np.where(np.arange(2 * n) % 2 == 0, a, b)
    return np.stack([r * np.cos(t), r * np.sin(t)], 1)


LOOKS = {
    "star": lambda: _union(_burst(5, 100, 52)),
    "fish": lambda: _union(_oval(-12, 0, 74, 46), [(38, 0), (100, -50), (84, 0), (100, 50)], [(-20, -38), (20, -72), (34, -30)]),
    "cat": lambda: _union(_oval(0, 14, 78, 68), [(-76, 6), (-68, -84), (-14, -46)], [(76, 6), (68, -84), (14, -46)]),
    "mushroom": lambda: _union(_oval(0, -14, 92, 62), [(-34, 20), (34, 20), (44, 92), (-44, 92)]),
    "bottle": lambda: _union([(-24, -100), (24, -100), (24, -48), (58, -14), (58, 100), (-58, 100), (-58, -14), (-24, -48)]),
    "bulb": lambda: _union(_oval(0, -24, 70), [(-34, 30), (34, 30), (28, 92), (-28, 92)]),
    "crown": lambda: _union([(-96, 70), (-100, -46), (-52, 4), (0, -82), (52, 4), (100, -46), (96, 70)]),
    "cloud": lambda: _union(_oval(-52, 18, 44), _oval(0, -14, 56), _oval(54, 16, 46), [(-60, 20), (60, 20), (60, 60), (-60, 60)]),
    "flower": lambda: _union(_oval(0, 0, 46), *[_oval(56 * math.cos(a), 56 * math.sin(a), 40) for a in np.arange(6) * TAU / 6]),
    "apple": lambda: _union(_oval(-30, 10, 56, 66), _oval(30, 10, 56, 66), _oval(18, -72, 28, 13, turn=-.6)),
    "ghost": lambda: _union(_oval(0, -24, 70), [(-70, -24), (70, -24), (70, 92), (36, 62), (0, 92), (-36, 62), (-70, 92)]),
    "drop": lambda: _union(_oval(0, 34, 62), [(-58, 12), (0, -100), (58, 12)]),
    "gem": lambda: _union([(-54, -70), (54, -70), (100, -20), (0, 92), (-100, -20)]),
    "duck": lambda: _union(_oval(-6, 34, 84, 50), _oval(44, -36, 42), [(76, -44), (112, -28), (76, -16)], [(-84, 30), (-104, -18), (-40, 10)]),
    "rocket": lambda: _union(_oval(0, -14, 40, 86), [(-34, 14), (-78, 78), (-24, 62)], [(34, 14), (78, 78), (24, 62)], [(-24, 50), (24, 50), (14, 94), (-14, 94)]),
    "bear": lambda: _union(_oval(0, 12, 76, 70), _oval(-54, -52, 30), _oval(54, -52, 30)),
}
swarm.SHAPES.update({"look_" + k: f for k, f in LOOKS.items()})


# ---------------------------------------------------------------- colours
# colours of a whole video: a closed ring of colours in place of the rainbow
PALETTES = {"rainbow": None, "sunset": [(255, 94, 58), (255, 196, 70), (255, 70, 140), (140, 60, 220)], "ocean": [(0, 220, 255), (30, 110, 255), (120, 255, 220), (235, 250, 255)], "candy": [(255, 110, 190), (120, 220, 255), (255, 235, 130), (190, 140, 255)],
            "lava": [(255, 60, 30), (255, 150, 20), (255, 235, 120), (190, 20, 60)], "forest": [(60, 210, 90), (200, 235, 90), (20, 150, 130), (255, 240, 170)], "royal": [(255, 205, 80), (110, 70, 255), (255, 250, 230), (200, 60, 210)],
            "ice": [(230, 248, 255), (110, 190, 255), (170, 150, 255), (70, 240, 240)], "neon": [(255, 30, 160), (40, 255, 200), (255, 250, 60), (60, 120, 255)], "berry": [(230, 40, 100), (255, 160, 190), (120, 40, 200), (255, 95, 60)],
            "autumn": [(235, 120, 40), (180, 50, 40), (250, 205, 110), (120, 140, 60)], "mono": [(255, 255, 255), (120, 160, 255), (210, 225, 255), (70, 90, 230)]}
_NOW = ["rainbow"]


def use(style):
    """the colours of this video"""
    _NOW[0] = (style or {}).get("palette", "rainbow")


def hue(h, s=.82, v=1.0):
    """hue 0..1 (array) -> RGB 0..255"""
    h = np.asarray(h, float) % 1
    ring = PALETTES[_NOW[0]]
    if ring:
        p = np.array(ring + ring[:1], float)
        k = np.minimum((h * len(ring)).astype(int), len(ring) - 1)
        u = (h * len(ring) - k)[..., None]
        c = p[k] * (1 - u) + p[k + 1] * u
        return np.clip((c + (255 - c) * max(0.0, .82 - s) * .8) * np.asarray(v), 0, 255)
    q = np.stack([h * 179.99, np.full(h.shape, s * 255), np.full(h.shape, v * 255)], -1).astype(np.uint8)
    return cv2.cvtColor(q.reshape(-1, 1, 3), cv2.COLOR_HSV2RGB).reshape(*h.shape, 3).astype(float)


PAL = [[(255, 72, 88), (255, 214, 64), (38, 208, 206)], [(120, 70, 255), (255, 84, 170), (255, 196, 80)], [(0, 200, 255), (20, 90, 255), (255, 255, 255)],
       [(255, 120, 40), (255, 40, 90), (120, 20, 160)], [(60, 230, 130), (250, 245, 90), (20, 120, 220)], [(255, 236, 200), (255, 130, 110), (90, 60, 200)]]


def pattern(name, w, h, rng):
    """RGB picture w x h"""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    x, y = (x - w / 2) / (h / 2), (y - h / 2) / (h / 2)
    r, a = np.hypot(x, y), np.arctan2(y, x) / TAU
    z = rng.random()
    if name in ("wheel", "target", "swirl", "waves", "rainbow", "petals"):
        t = {"wheel": a, "target": r * .9, "swirl": a + r * .9, "waves": y * .5 + .09 * np.sin(x * 7), "rainbow": x * .32 + y * .32, "petals": .5 * np.abs(np.sin(a * TAU * 3)) + r * .5}[name]
        return hue(t + z).astype(np.uint8)
    p = np.array((PALETTES[_NOW[0]] or PAL[int(z * len(PAL))])[:3], np.float32)
    t = {"rings": np.floor(r * 5.5), "stripes": np.floor((x + y) * 3.4 + 50), "pinwheel": np.floor((a + r * .35) * 12 + 60), "checks": np.floor(x * 4 + 40) + np.floor(y * 4 + 40), "bands": np.floor(y * 4 + 40 + .5 * np.sin(x * 5))}[name]
    return p[(t.astype(int)) % 3].astype(np.uint8)


PATTERNS = ("wheel", "target", "swirl", "waves", "rainbow", "petals", "rings", "stripes", "pinwheel", "checks", "bands")


# ---------------------------------------------------------------- scenes
class Pure(Scene):
    """no question: a rule, a big counter, a bar"""
    label, thumb_at, options = "BALLS", .97, ()

    @property
    def v(self):
        """number of the variation (0..54): slices, waves, thickness ... for the scenes without a picture inside"""
        a, _, k = self.job["code"].partition("+")
        return PATTERNS.index(a) + len(PATTERNS) * int(k or 0)

    def base(self, **k):
        return dict(super().base(**k), plain=True, solved=())

    def hud(self, i):
        n = self.count(min(i, self.shown - 1))
        return self.base(rule=self.rule, label=self.label, number=f"{n:,}", pulse=0, fill=n / self.total)

    def best(self):
        return int(self.shown * self.thumb_at)

    def chapter(self):
        return f"{self.name} ({self.total:,} {self.label.capitalize()})"

    def eye(self, i):
        """where the camera looks in the first seconds: the thing that moves"""
        return None

    def lens(self, i):
        """(closer, x, y): starts close to the first ball and moves back, goes in a little for the finale"""
        e, t = self.eye(i), i / FPS
        a = (i - self.shown) / FPS
        z = 1 + (.06 * math.sin(min(1, a / .5) * math.pi / 2) if a > 0 else 0)
        if e is None or t >= 4.2:
            return z, 0.0, 0.0
        u = max(0.0, (t - 1.2) / 3.0)
        return z + .75 * (1 - u * u * (3 - 2 * u)), float(e[0]), float(e[1])

    def ring(self, b, w=6, col=(235, 240, 255)):
        b.wall(self.A.pts, col, w)


class Fill(Pure, Build):
    def __init__(self, job):
        Scene.__init__(self, job)
        m = job["machine"].split(":")[1]
        self.back, self.art = False, {}
        self.R = build.simulate(m, job["shape"], job["balls"], job["sim"], job["speed"])
        q = build.M[m]
        self.rule, self.name, self.solid = q[4], q[5], bool(q[1])
        self.A, self.code = self.R.arena, job["code"]
        self.col = B.quiz.colours(self.picture(1), self.A, self.R.pos[-1], self.R.r)
        self.n1 = self.shown = self.R.frames
        self.length = self.n1 + int(HOLD * FPS)
        h = self.rng.random()
        self.edge = hue(np.array([h]), .35)[0]
        self.beam = (255, 45, 60) if not self.solid else hue(np.array([h + .4]), .65)[0]
        self.counts = [len(p) for p in self.R.pos]
        self.total, self.bound = max(self.counts), max(-self.A.x0, self.A.x1)
        c = self.R.pos[-1] - self.A.mid
        self.far = np.hypot(*c.T) / (np.hypot(*c.T).max() + 1e-6)

    def picture(self, K):
        if K not in self.art:
            self.art[K] = pattern(self.job["code"], int((self.A.x1 - self.A.x0) * K) + 1, int((self.A.y1 - self.A.y0) * K) + 1, random.Random(self.job["seed"] + 5))
        return self.art[K]

    def count(self, i):
        return self.counts[min(i, self.n1 - 1)]

    def eye(self, i):
        """mean of all balls, smooth over half a second"""
        q = [self.R.pos[k].mean(0) for k in range(max(0, i - 15), min(self.n1, i + 16), 3) if len(self.R.pos[k])]
        return np.mean(q, 0) if q else None

    def finish(self, b, age):
        """light runs from the middle to the wall, twice"""
        X, C, K = self.R.pos[-1], self.col, b.S
        if ("full", K) not in self.art:                      # the last gaps close: the shape always ends full
            m = np.zeros((int((self.A.y1 - self.A.y0) * K) + 1, int((self.A.x1 - self.A.x0) * K) + 1), np.uint8)
            cv2.fillPoly(m, [np.round((self.A.pts - (self.A.x0, self.A.y0)) * K * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
            im = cv2.resize(self.picture(1), (m.shape[1], m.shape[0]), interpolation=cv2.INTER_LINEAR)
            self.art = {k: v for k, v in self.art.items() if not isinstance(k, tuple)}     # the camera moves: keep only one size
            self.art["full", K] = ((im * .86).astype(np.uint8), m)
        b.paste(*self.art["full", K], self.A.x0, self.A.y0, ease(age / .5))
        k = sum(np.exp(-((self.far - (age - q) / .55) / .10) ** 2) for q in (.05, .75))[:, None]
        b.balls(X, self.R.r, C + (255 - C) * np.clip(k, 0, .85))
        b.wall(self.A.pts, (255, 255, 255), 8)

    def best(self):
        return next(i for i, n in enumerate(self.counts) if n >= .86 * self.total)


def _sorting(kind, a):
    """-> list of (i, j) swaps that sort the list a"""
    a, out, n = list(a), [], len(a)

    def sw(i, j):
        a[i], a[j] = a[j], a[i]
        out.append((i, j))
    if kind == "quick":
        todo = [(0, n - 1)]
        while todo:
            lo, hi = todo.pop()
            if lo >= hi:
                continue
            p, k = a[(lo + hi) // 2], lo
            sw((lo + hi) // 2, hi)
            for i in range(lo, hi):
                if a[i] < p:
                    if i != k:
                        sw(i, k)
                    k += 1
            sw(k, hi)
            todo += [(k + 1, hi), (lo, k - 1)]
    elif kind == "heap":
        def down(i, m):
            while 2 * i + 1 < m:
                c = 2 * i + 1
                c += c + 1 < m and a[c + 1] > a[c]
                if a[c] <= a[i]:
                    return
                sw(i, c)
                i = c
        for i in range(n // 2 - 1, -1, -1):
            down(i, n)
        for m in range(n - 1, 0, -1):
            sw(0, m)
            down(0, m)
    elif kind == "shell":
        g = n // 2
        while g:
            for i in range(g, n):
                j = i
                while j >= g and a[j - g] > a[j]:
                    sw(j, j - g)
                    j -= g
            g //= 2
    elif kind == "comb":
        g, go = n, True
        while g > 1 or go:
            g, go = max(1, int(g / 1.3)), False
            for i in range(n - g):
                if a[i] > a[i + g]:
                    sw(i, i + g)
                    go = True
    else:                                                    # cycle: every swap puts one slice where it belongs
        for i in range(n):
            while a[i] != i:
                sw(i, a[i])
    return out


class Swap(Pure):
    label, rule_ = "SWAPS", {"quick": ("Every *SWAP* brings the colours home", "Quick Sort"), "heap": ("The *BIGGEST* goes last, again and again", "Heap Sort"), "shell": ("*FAR* swaps first, near swaps last", "Shell Sort"),
                             "comb": ("The *COMB* gets finer and finer", "Comb Sort"), "cycle": ("Every *SWAP* puts one slice in place", "Cycle Sort")}

    def __init__(self, job):
        super().__init__(job)
        kind, self.view = job["machine"].split(":")[1:]
        self.rule, self.name = self.rule_[kind]
        self.code, self.A = job["code"], Arena("circle")
        r = np.random.default_rng(job["sim"])
        self.n = int({"quick": 360, "heap": 220, "shell": 300, "comb": 320, "cycle": 420}[kind] * (.45, .62, .8, 1.0, 1.12)[self.v % 5])
        self.a0 = r.permutation(self.n)
        self.sw = _sorting(kind, self.a0)
        self.total, self.bound = len(self.sw), 470
        self.shown = int(min(24, max(16, 13 + self.total / 260)) * FPS)
        self.length = self.shown + int(HOLD * FPS)
        u = np.arange(self.shown) / (self.shown - 1)
        self.at = np.round(self.total * np.clip(.25 * u + .75 * u ** 2.2, 0, 1)).astype(int)      # slow at first: one can follow every swap
        self.col = hue(np.arange(self.n) / self.n + self.rng.random(), .85)
        self.now, self.k = self.a0.copy(), 0

    def count(self, i):
        return int(self.at[i])

    def draw(self, b, i):
        b.begin()
        k = int(self.at[min(i, self.shown - 1)])
        if k < self.k:
            self.now, self.k = self.a0.copy(), 0
        fresh = self.sw[self.k:k]
        for p, q in fresh:
            self.now[p], self.now[q] = self.now[q], self.now[p]
        self.k = k
        hot = {p for s in self.sw[max(0, k - 3):k] for p in s} if i < self.shown else set()
        age = (i - self.shown) / FPS
        t = -math.pi / 2 + np.arange(self.n + 1) * TAU / self.n + (.5 * ease(age / 2.4) if age > 0 else 0)
        v = self.now / self.n
        R = {"wheel": np.full(self.n, 452.0), "spikes": 130 + 322 * v, "gap": 452 - 200 * np.minimum(1, 2 * np.abs((v - np.arange(self.n) / self.n + .5) % 1 - .5)), "crown": 290 + 160 * np.abs(np.sin(v * math.pi * (3 + self.v % 5))),
             "ring": np.full(self.n, 452.0), "sun": 200 + 125 * (1 + np.sin(v * TAU * (4 + self.v % 6)))}[self.view]
        r0 = {"wheel": 0, "spikes": 60, "gap": 40, "crown": 150, "ring": 250 + 12 * (self.v % 6), "sun": 90}[self.view]
        c, s = np.cos(t), np.sin(t)
        for m in range(self.n):
            col = self.col[self.now[m]]
            if m in hot:
                col = np.array((255, 255, 255))
            elif age > 0:
                col = col + (255 - col) * .8 * math.exp(-((m / self.n - age / .9) / .05) ** 2)
            q = R[m]
            cv2.fillPoly(b.img, [b.P([(r0 * c[m], r0 * s[m]), (q * c[m], q * s[m]), (q * c[m + 1], q * s[m + 1]), (r0 * c[m + 1], r0 * s[m + 1])])], B.bgr(col), cv2.LINE_AA, B.SHIFT)
        self.ring(b)
        b.glow(.35)

    def notes(self, N):
        last = 0
        for i in range(0, self.shown, 4):
            if self.at[i] > last:
                p, q = self.sw[self.at[i] - 1]
                N.hit(i / FPS, 300 * math.sin(p), .6, .15 + .8 * self.a0[p] / self.n, False)
                last = self.at[i]
        for q in range(5):
            N.hit(self.shown / FPS + q * .1, 0, 1.0, .4 + q * .14, True)


class Cells(Pure):
    label, rule, name = "CELLS", "Every cell *DIVIDES* until the dish is full", "Cell Division"

    def __init__(self, job):
        super().__init__(job)
        self.code, self.A = job["code"], Arena(job["shape"])
        self.bound = max(-self.A.x0, self.A.x1)
        r, cap, way = np.random.default_rng(job["sim"]), job["balls"], job["machine"].split(":")[1]
        self.name, self.rule = dict(mix=("Cell Division", self.rule), two=("Two Families", "*TWO* families of cells fight for the space"), rainbow=("Rainbow Cells", "Every new cell gets its *OWN* colour"))[way]
        s = swarm.Swarm(self.A, cap)
        s.g[:], s.eb, s.ew, s.drag = 0, 0.0, 0.0, 9.0
        s.add([self.A.mid + (1.0, 0.0)], [(0, 0)], 60)
        h, self.pos, self.hue, self.ev = np.zeros(cap), [], [], []
        span, last = job["speed"], np.zeros(cap)
        h[0], t = 0.0, 0.0
        while True:
            want = min(cap, int(2 ** (t / span * math.log2(cap)))) if t < span else cap
            n = s.n
            if n < want:
                k = min(want - n, n)
                i = np.argsort(last[:n] + r.uniform(0, .25 * span / math.log2(cap), n))[:k]        # who waited longest divides
                a = r.uniform(0, TAU, len(i))
                d = np.stack([np.cos(a), np.sin(a)], 1) * s.r[i][:, None] * .35
                s.x[i] -= d
                j = s.add(s.x[i] + 2 * d, 0, s.r[0])
                h[j] = h[i] + r.normal(0, dict(mix=.035, two=.004, rainbow=.0)[way], len(i)) + dict(mix=.5, two=.5, rainbow=0)[way] * (n == 1) + (way == "rainbow") * .55 / (1 + n) ** .8 * r.choice([-1, 1], len(i))
                last[i], last[j] = t, t
                self.ev += [(t, float(s.x[e, 0]), min(1.0, .4 + .6 / len(i))) for e in i[:3]]
            goal = math.sqrt(.80 * self.A.area / (s.n * math.pi))
            s.r[:s.n] += (goal - s.r[:s.n]) * .16
            s.step()
            t += 1 / FPS
            self.pos.append(s.x[:s.n].astype(np.float32))
            if s.n >= cap and t > span + .8:
                break
        self.h, self.total, self.shown = h, cap, len(self.pos)
        self.length = self.shown + int(HOLD * FPS)
        self.tint = self.rng.random()
        self.age = [min(1.0, i / 6) for i in range(7)]

    def count(self, i):
        return len(self.pos[i])

    def draw(self, b, i):
        from scipy.spatial import Voronoi
        b.begin()
        X = self.pos[min(i, self.shown - 1)].astype(float)
        n, age = len(X), (i - self.shown) / FPS
        far = np.array([(math.cos(a) * 4000, math.sin(a) * 4000) for a in np.arange(12) * TAU / 12 + .1])
        V = Voronoi(np.vstack([X + np.arange(n)[:, None] * 1e-6, far]))
        C = hue(self.tint + self.h[:n] * .9, .74, .95)
        if age > 0:
            d = np.hypot(*(X - self.A.mid).T) / 560
            C = C + (255 - C) * .8 * np.exp(-((d - age / .7) / .09) ** 2)[:, None]
        size = math.sqrt(self.A.area / n / math.pi)
        for k in range(n):
            q = V.vertices[V.regions[V.point_region[k]]]
            q = X[k] + (np.clip(q, -1500, 1500) - X[k]) * (1 - min(.16, 1.6 / size + .02))
            cv2.fillPoly(b.img, [b.P(q)], B.bgr(C[k]), cv2.LINE_AA, B.SHIFT)
        if size > 9:
            b.balls(X, size * .26, C * .42, shine=False)
            b.balls(X - size * .05, size * .10, C * .3 + 170, shine=False)
        m = np.full(b.img.shape[:2], 255, np.uint8)          # only inside the dish
        cv2.fillPoly(m, [b.P(self.A.pts)], 0, cv2.LINE_AA, B.SHIFT)
        b.img[m > 127] = 0 if b.back is None else b.behind[m > 127]
        self.ring(b, 8, (190, 225, 255))
        b.glow(.3)

    def notes(self, N):
        end, last = self.shown / FPS, -1
        for t, x, g in self.ev:
            if t - last > .055:
                N.hit(t, x, g, min(1.0, t / end), g > .6)
                last = t
        for q in range(4):
            N.hit(end + q * .1, 0, 1.0, .5 + q * .16, True)


def _cut(q, p, a):
    """convex polygon cut by a line through p with the angle a"""
    nx, ny = -math.sin(a), math.cos(a)
    d = (q[:, 0] - p[0]) * nx + (q[:, 1] - p[1]) * ny
    L, R = [], []
    for k in range(len(q)):
        u, v, e, f = q[k], q[(k + 1) % len(q)], d[k], d[(k + 1) % len(q)]
        (L if e >= 0 else R).append(u)
        if (e >= 0) != (f >= 0):
            c = u + (v - u) * (e / (e - f))
            L.append(c)
            R.append(c)
    return np.array(L), np.array(R)


class Shatter(Pure):
    label, rule, name = "SHARDS", "The steel ball *BREAKS* every shard it hits", "Breaking Glass"

    def __init__(self, job):
        super().__init__(job)
        self.code, self.A, self.bound = job["code"], Arena("circle"), 470
        r = np.random.default_rng(job["sim"])
        t = np.arange(240) * TAU / 240
        rim = np.stack([np.cos(t), np.sin(t)], 1) * 452
        many, S = (int(q) for q in job["machine"].split(":")[1:])
        if many > 1:
            self.rule, self.name = f"*{'TWO' if many == 2 else 'THREE'}* steel balls break every shard they hit", f"{'Two' if many == 2 else 'Three'} Glass Breakers"
        w, rim = 240 // S, np.vstack([rim, rim[:1]])
        G = [np.vstack([[(0.0, 0.0)], rim[k * w:k * w + w + 1]]) for k in range(S)]
        im = pattern(job["code"], 941, 941, random.Random(job["seed"] + 5)).astype(float)
        tone = lambda q: im[int(np.clip(q[:, 1].mean() + 470, 0, 940)), int(np.clip(q[:, 0].mean() + 470, 0, 940))]        # noqa: E731
        R, XX = 34, [np.array([300 * math.sin(k * TAU / many), -300 * math.cos(k * TAU / many)]) for k in range(many)]
        VV, WW = [np.array([640.0 * (-1) ** k, 180.0]) * job["speed"] for k in range(many)], [0] * many
        self.parts, self.path, self.n, self.ev = [[g, tone(g), 0, 10 ** 9, r.normal(0, 1, 2)] for g in G], [], [], []       # polygon, colour, born, gone, drift
        live, goal, f = list(range(S)), job["balls"], 0
        while f < 26 * FPS and (len(live) < goal or f < 15 * FPS):
            for z in range(many):
                x, v, wait = XX[z], VV[z], WW[z]
                v[1] += 420 / FPS
                x = x + v / FPS
                d = np.hypot(*x)
                if d > 452 - R:
                    u = x / d
                    x = u * (452 - R)
                    w = v @ u
                    if w > 0:
                        v = v - 2 * w * u
                    a = r.uniform(-.35, .35)
                    v = v @ np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
                    v *= 760 * job["speed"] / np.hypot(*v)
                    self.ev.append((f / FPS, x[0], 1.0, True))
                    wait = 0
                wait -= 1
                if wait <= 0 and len(live) < min(goal, S * (goal / S) ** ((f / FPS + 1.2) / 17) + 3):        # steady growth, full after 16 s
                    wait = 5
                    near = [k for k in live if np.hypot(*(self.parts[k][0].mean(0) - x)) < R + 46 or (len(live) < 60 and cv2.pointPolygonTest(self.parts[k][0].astype(np.float32), (float(x[0]), float(x[1])), False) >= 0)]
                    if wait == 5 and self.ev and self.ev[-1][3] and self.ev[-1][0] > (f - 6) / FPS:       # a hard hit: cracks run through the biggest pieces too
                        near = list(dict.fromkeys(near + sorted(live, key=lambda k: -cv2.contourArea(self.parts[k][0].astype(np.float32)))[:4 + len(live) // 12]))
                    hits = 0
                    for k in near:
                        g, c, born, _, _ = self.parts[k]
                        area = cv2.contourArea(g.astype(np.float32))
                        if area < 130 or f - born < 9:
                            continue
                        p = g.mean(0) + r.normal(0, math.sqrt(area) * .10, 2)
                        e = np.linalg.eigh(np.cov(g.T))[1][:, 0]                 # across the long side: no needles
                        new = [q for q in _cut(g, p, math.atan2(e[1], e[0]) + r.normal(0, .35)) if len(q) > 2]
                        if len(new) < 2:
                            continue
                        self.parts[k][3] = f
                        live.remove(k)
                        for q in new:
                            live.append(len(self.parts))
                            self.parts.append([q, tone(q) * r.uniform(.86, 1.08), f, 10 ** 9, r.normal(0, 1, 2)])
                        hits += 1
                    if hits:
                        self.ev.append((f / FPS, x[0], min(1.0, .4 + hits * .1), False))
                XX[z], VV[z], WW[z] = x, v, wait
            self.path.append(np.array(XX))
            self.n.append(len(live))
            f += 1
        self.shown, self.total = f, len(live)
        self.length = f + int(HOLD * FPS)

    def count(self, i):
        return self.n[i]

    def draw(self, b, i):
        b.begin()
        k, age = min(i, self.shown - 1), (i - self.shown) / FPS
        for g, c, born, gone, d in self.parts:
            if born <= k < gone:
                m = g.mean(0)
                u = (k - born) / FPS
                q = m + (g - m) * (.985 - .02 * min(1, u * 3)) + (d * 7 * math.exp(-5 * u) * math.sin(min(1, u * 9) * math.pi) if born else 0)
                col = np.clip(c + 190 * math.exp(-7 * u) * (born > 0), 0, 255)
                if age > 0:
                    col = col + (255 - col) * .85 * math.exp(-((np.hypot(*m) / 470 - age / .6) / .1) ** 2)
                P = b.P(q)
                cv2.fillPoly(b.img, [P], B.bgr(col), cv2.LINE_AA, B.SHIFT)
                cv2.polylines(b.img, [P], True, B.bgr(col * .45 + 120), max(1, int(1.2 * b.S)), cv2.LINE_AA, B.SHIFT)
        x = self.path[k]
        if age < 0:
            b.balls(x, 36, np.full((len(x), 3), (30, 32, 40)), shine=False)
            b.balls(x, 32, np.full((len(x), 3), (205, 212, 224)))
        self.ring(b, 7)
        b.glow(.25)

    def notes(self, N):
        end = self.shown / FPS
        for t, x, g, big in self.ev:
            N.hit(t, float(x), g, min(1.0, .2 + .8 * t / end), big)
        for q in range(4):
            N.hit(end + q * .1, 0, 1.0, .5 + q * .16, True)


POLY = {3: "TRIANGLE", 4: "SQUARE", 5: "PENTAGON", 6: "HEXAGON", 8: "OCTAGON"}


class Spiral(Pure):
    label, name = "TOUCHES", "The Spiral"

    def __init__(self, job):
        super().__init__(job)
        self.code, self.A, self.bound = job["code"], Arena("circle"), 470
        self.view = job["machine"].split(":")[1]
        self.rule = {"rings": "Every ring is a bit *SLOWER*. Watch them meet again", "swing": "Every ball *SWINGS* a bit slower than the one before", "web": "Dots leave together and *WEAVE* a web",
                     **{f"poly{k}": f"Every dot runs around its own *{w}*" for k, w in POLY.items()}}[self.view]
        if self.view in ("rings", "web"):
            self.name = ("The Spiral", "The Slow Rings")[self.v % 2] if self.view == "rings" else "The Web"
        elif self.view[:4] == "poly":
            self.name = f"The {POLY[int(self.view[4:])].title()} Race"
        self.n = job["balls"]
        self.shown = int(26 * FPS)
        self.length = self.shown + int(HOLD * FPS)
        u = np.arange(self.shown + 1) / self.shown
        k = np.arange(self.n)
        self.turns = 6 + self.n - k if self.view != "swing" else 8 + (self.n - k) * .5                # whole turns: all are back at the start in the end
        self.r = 60 + (445 - 60) * (k + 1) / self.n
        T = u[:, None] * self.turns[None] * (1 if self.view != "swing" else 2)
        self.hit = np.floor(T[1:] + 1e-9) > np.floor(T[:-1] + 1e-9)
        self.sum = np.cumsum(self.hit.sum(1))
        self.total = int(self.sum[-1])
        self.col = hue(k / self.n * .85 + self.rng.random(), .8)

    def count(self, i):
        return int(self.sum[i])

    def spots(self, i):
        u = i / self.shown
        if self.view == "swing":
            a = math.pi / 2 + 1.35 * np.cos(u * self.turns * TAU)
        else:
            a = -math.pi / 2 + u * self.turns * TAU * (1 if self.v % 4 < 2 else (-1.0) ** np.arange(self.n))
        if self.view[:4] == "poly":                          # along the sides of a polygon
            k = int(self.view[4:])
            t = (a + math.pi / 2) % TAU / TAU * k
            i0, q = np.floor(t), (t - np.floor(t))[:, None]
            c = lambda i: np.stack([np.cos(i * TAU / k - math.pi / 2), np.sin(i * TAU / k - math.pi / 2)], 1)      # noqa: E731
            return (c(i0) * (1 - q) + c(i0 + 1) * q) * self.r[:, None]
        return np.stack([self.r * np.cos(a), self.r * np.sin(a) - (0 if self.view != "swing" else 0)], 1)

    def draw(self, b, i):
        k, age = min(i, self.shown), (i - self.shown) / FPS
        b.begin(trails=self.view != "web" and age < 0)
        X = self.spots(k)
        glow = np.zeros(self.n)
        for q in range(12):
            if 0 <= k - q - 1 < self.shown:
                glow = np.maximum(glow, self.hit[k - q - 1] * (1 - q / 12))
        if self.view == "web":
            for q in range(self.n - 1):
                b.line(X[q:q + 2], self.col[q] * .8, 3)
            for q in range(0, self.n - 6, 2):
                b.line(X[[q, q + 6]], self.col[q] * .35, 1.5)
        elif self.view[:4] == "poly":
            k = int(self.view[4:])
            t = np.arange(k) * TAU / k - math.pi / 2
            for q in range(self.n):
                b.line(np.stack([np.cos(t), np.sin(t)], 1) * self.r[q], self.col[q] * (.16 + .5 * glow[q]), 1.8, True)
        elif self.view == "rings":
            for q in range(self.n):
                cv2.circle(b.img, b.P((0, 0)).tolist(), int(self.r[q] * b.S * B.ONE), B.bgr(self.col[q] * (.14 + .5 * glow[q])), max(1, int(b.S * 1.5)), cv2.LINE_AA, B.SHIFT)
        else:
            for q in range(self.n - 1):
                b.line(X[q:q + 2], self.col[q] * .5, 2)
        b.line([(0, 0), (0, -452)] if self.view != "swing" else [(0, 0), (0, 452)], np.array((90, 96, 112)), 2)
        z = 1 + (.5 * math.exp(-3 * age) if age > 0 else 0)
        b.balls(X, (5 + 190 / self.n) * (1 + .5 * glow) * z, self.col + (255 - self.col) * .7 * glow[:, None])
        self.ring(b)
        b.glow(.7)

    def notes(self, N):
        last = -1
        for f in np.nonzero(self.hit.any(1))[0]:
            if f - last >= 3:
                q = np.nonzero(self.hit[f])[0]
                N.hit(f / FPS, 0, min(1.0, .5 + .06 * len(q)), 1 - float(q.mean()) / self.n, len(q) > 3)
                last = f


class Ripple(Pure):
    label, rule, name, thumb_at = "DROPS", "Every drop makes a *WAVE* through all the dots", "The Ripples", .72

    def __init__(self, job):
        super().__init__(job)
        self.code, self.A, self.bound = job["code"], Arena("circle"), 560
        r = np.random.default_rng(job["sim"])
        way, field = job["machine"].split(":")[1:]
        self.rule, self.name = dict(rain=(self.rule, "The Ripples"), ring=("Drops fall in a *CIRCLE*. The waves meet in the middle", "The Ripple Ring"), heart=("Every drop hits the *SAME* place", "The Pulse"), walk=("The drops *WALK* over the water", "Walking Drops"))[way]
        p = [(0.0, 0.0)]
        for k in range(1, 27):
            t = np.arange(6 * k) * TAU / (6 * k)
            p += list(np.stack([np.cos(t), np.sin(t)], 1) * k / 26)
        self.p = np.array(p) if field == "round" else np.stack(np.meshgrid(np.linspace(-.82, .82, 47), np.linspace(-.82, .82, 47)), -1).reshape(-1, 2)
        self.shown, t, self.drops = int(23 * FPS), .3, []
        while t < 21:
            e = t / 21
            k = len(self.drops)
            q = dict(rain=(r.uniform(0, .75) ** .7, r.uniform(0, TAU)), ring=(.7, k * TAU / 6), heart=(0, 0), walk=(.62 * math.sin(k * .55), k * .21))[way]
            self.drops.append((t, q[0] * math.cos(q[1]) * (e > .08 or way != "rain"), q[0] * math.sin(q[1]) * (e > .08 or way != "rain"), .55 + .25 * r.random()))
            t += 1.5 - 1.32 * min(1, e * 1.25)
        self.length, self.total = self.shown + int(HOLD * FPS), len(self.drops)
        self.tint, self.wave, self.dot = self.rng.random(), 17 + 2 * (self.v % 11), (7.0, 9.5, 12.0)[self.v % 3]

    def count(self, i):
        return sum(q[0] <= i / FPS for q in self.drops)

    def draw(self, b, i):
        b.begin()
        t, z = i / FPS, np.zeros(len(self.p))
        for t0, x, y, g in self.drops:
            u = t - t0
            if 0 < u < 3.4:
                d = np.hypot(self.p[:, 0] - x, self.p[:, 1] - y)
                z += g * np.sin(self.wave * (d - .62 * u)) * np.exp(-((d - .62 * u) / .17) ** 2) * math.exp(-.75 * u)
        a = .22 * t
        x, y = self.p[:, 0] * math.cos(a) - self.p[:, 1] * math.sin(a), self.p[:, 0] * math.sin(a) + self.p[:, 1] * math.cos(a)
        k = 1 / (1.55 - .42 * y)
        P = np.stack([x * k * 640, (y * .60 - z * .30) * k * 760 - 30], 1)
        o = np.argsort(y)
        C = hue(self.tint + .22 * np.hypot(*self.p.T) + .28 * z, .78)
        C = np.clip(C * (.72 + .5 * np.clip(.4 + z, 0, 1.2))[:, None], 0, 255)
        b.balls(P[o], (self.dot * k * (1 + .35 * np.clip(z, -.6, 1)))[o], C[o])
        for t0, dx, dy, _ in self.drops:                     # the drop falls in
            u = t0 - t
            if 0 < u < .35:
                qx, qy = dx * math.cos(a) - dy * math.sin(a), dx * math.sin(a) + dy * math.cos(a)
                k = 1 / (1.55 - .42 * qy)
                b.balls([(qx * k * 640, qy * .6 * k * 760 - 30 - 1500 * u)], 13, np.array([(255, 255, 255)]))
        b.glow(.5)

    def notes(self, N):
        for t, x, y, g in self.drops:
            N.hit(t, x * 500, .9, .2 + .75 * t / 23, True)


def _fly(rng, seconds, R, r=lambda k: 12.0, g=900.0, v=640.0, jitter=.10, wall=None):
    """one ball under gravity in a round room, every bounce as fast as the one before -> places a picture, bounces [(frame, x, y)].
    r(k) = size after k bounces. wall(k, x, y, t) = radius of the room for the ball, or None: it passed a gap"""
    a = rng.uniform(0, TAU)
    p, q = [R * .25 * math.cos(a), -R * .3], [v * .5 * math.cos(a), v * .2]
    P, H, n, sub = [], [], int(seconds * FPS), 6
    e0 = .5 * v * v
    for f in range(n):
        P.append((p[0], p[1]))
        for _ in range(sub):
            dt = 1 / FPS / sub
            q[1] += g * dt
            p[0] += q[0] * dt
            p[1] += q[1] * dt
            k = len(H)
            room = R if wall is None else wall(p[0], p[1], (f + _ / sub) / FPS)
            if room is None:
                continue
            d = math.hypot(*p)
            lim = room - r(k)
            if d > lim:
                nx, ny = p[0] / d, p[1] / d
                vn = q[0] * nx + q[1] * ny
                p[0], p[1] = nx * max(0.0, lim), ny * max(0.0, lim)
                if vn > 0:
                    q[0], q[1] = q[0] - 2 * vn * nx, q[1] - 2 * vn * ny
                    c = rng.uniform(-jitter, jitter)
                    q[0], q[1] = q[0] * math.cos(c) - q[1] * math.sin(c), q[0] * math.sin(c) + q[1] * math.cos(c)
                    w = math.sqrt(max(.35 * e0, e0 - g * (-p[1])) * 2) / (math.hypot(*q) + 1e-9)       # the same energy as at the start
                    q[0], q[1] = q[0] * w, q[1] * w
                    H.append((f, nx * room, ny * room))
                    if r(len(H)) >= room - 1.5:
                        P.append((0.0, 0.0))
                        return np.array(P), H
    return np.array(P), H


class Grow(Pure):
    label, name, thumb_at = "BOUNCES", "The Growing Ball", .80

    def __init__(self, job):
        super().__init__(job)
        self.code, self.A, self.bound, self.R = job["code"], Arena("circle"), 470, 440.0
        self.view = job["machine"].split(":")[1]
        self.rule = {"glow": "Every bounce makes the ball *BIGGER*. Wait until it fills the room", "rings": "Every bounce leaves a *RING* and makes the ball bigger"}[self.view]
        best = None
        for k in range(22):                                  # the growth that fills the room in about 20 seconds
            q = 1.045 * 1.006 ** k
            size = lambda n, q=q: 16.0 * q ** n                                                                       # noqa: E731
            P, H = _fly(random.Random(job["sim"] + k), 40, self.R, size, 1100.0, 1000.0)
            t = abs(len(P) / FPS - 20)
            if best is None or t < best[0]:
                best = (t, P, H, q)
        _, self.X, self.H, self.q = best
        self.shown = len(self.X)
        self.length, self.total = self.shown + int(HOLD * FPS), len(self.H)
        self.at = np.array([h[0] for h in self.H])
        self.tint = self.rng.random()

    def eye(self, i):
        return self.X[min(max(0, i - 15), len(self.X) - 1):i + 16].mean(0)

    def count(self, i):
        return int(np.searchsorted(self.at, i, "right"))

    def size(self, n):
        return min(self.R, 16.0 * self.q ** n)

    def draw(self, b, i):
        b.begin(trails=False)
        k, age = min(i, self.shown - 1), (i - self.shown) / FPS
        n = self.count(k)
        col = hue(self.tint + n / max(60, self.total) * 1.6, .74)
        col = np.asarray(col).reshape(-1)[:3]
        if self.view == "rings":
            for j in range(max(0, n - 60), n):
                f = min(self.at[j], self.shown - 1)
                c = np.asarray(hue(self.tint + j / max(60, self.total) * 1.6, .74)).reshape(-1)[:3]
                cv2.circle(b.img, b.P(self.X[f]).tolist(), int(self.size(j) * b.S * B.ONE), B.bgr(c * (.16 + .6 * (1 - (n - j) / 61))), max(1, int(b.S * 2.5)), cv2.LINE_AA, B.SHIFT)
        else:
            for j in range(26, 0, -2):
                if k - j >= 0:
                    b.balls([self.X[k - j]], self.size(self.count(k - j)) * (1 - j * .012), np.array([col * (.42 * (1 - j / 28))]), False)
        since = k - self.at[n - 1] if n else 99
        pop = max(0, 1 - since / 9)
        r = self.size(n)
        b.balls([self.X[k]], r, np.array([col + (255 - col) * .45 * pop]))
        if n and since < 16:
            _, x, y = self.H[n - 1]
            cv2.circle(b.img, b.P((x, y)).tolist(), int((10 + 7 * since) * b.S * B.ONE), B.bgr(col * (1 - since / 16)), max(1, int(3 * b.S)), cv2.LINE_AA, B.SHIFT)
        if age > 0:
            z = max(0, 1 - age / .8)
            for j in range(9):
                cv2.circle(b.img, b.P((0, 0)).tolist(), int(self.R * ((age * .7 + j / 9) % 1) * b.S * B.ONE), B.bgr(255 - (255 - col) * .5), max(1, int((2 + 7 * z) * b.S)), cv2.LINE_AA, B.SHIFT)
        self.ring(b, 6, tuple(int(v) for v in 235 + (20 * pop) + 0 * col))
        b.glow(.7)

    def notes(self, N):
        for j, (f, x, _) in enumerate(self.H):
            N.hit(f / FPS, x, .55 + .4 * j / self.total, j / self.total, j % 4 == 0)
        for j in range(4):
            N.hit(self.shown / FPS + j * .1, 0, 1, .7 + .1 * j, True)


class Strings(Pure):
    label, name, thumb_at = "STRINGS", "The String Ball", .93

    def __init__(self, job):
        super().__init__(job)
        self.code, self.A, self.bound, self.R = job["code"], Arena("circle"), 470, 440.0
        self.view = job["machine"].split(":")[1]
        self.rule = {"ball": "Every bounce ties a new *STRING* to the ball", "chain": "Every bounce *CONNECTS* to all bounces before"}[self.view]
        self.X, H = _fly(random.Random(job["sim"]), 23, self.R, lambda n: 16.0, 700.0 + 160 * (self.v % 11) if self.view == "ball" else 500.0, 2000.0 if self.view == "ball" else 1150.0, .22)
        self.H = [(f, x, y) for f, x, y in H][:140 if self.view == "ball" else 30 + 2 * (self.v % 11)]
        self.shown = min(len(self.X) - 1, self.H[-1][0] + 40)
        self.at = np.array([h[0] for h in self.H])
        self.sum = np.arange(1, len(self.H) + 1) if self.view == "ball" else np.arange(1, len(self.H) + 1) * np.arange(len(self.H)) // 2
        self.length, self.total = self.shown + int(HOLD * FPS), int(self.sum[-1])
        self.col = hue(np.arange(len(self.H)) / len(self.H) * .9 + self.rng.random(), .8)

    def eye(self, i):
        return self.X[min(max(0, i - 15), len(self.X) - 1):i + 16].mean(0)

    def count(self, i):
        k = int(np.searchsorted(self.at, i, "right"))
        return int(self.sum[k - 1]) if k else 0

    def draw(self, b, i):
        b.begin()
        k, age = min(i, self.shown), (i - self.shown) / FPS
        n = int(np.searchsorted(self.at, k, "right"))
        X, light = self.X[k], (0 if age <= 0 else math.exp(-2.2 * age))
        for j in range(n):
            p = self.H[j][1:]
            new = max(0, 1 - (k - self.at[j]) / 14)
            c = self.col[j] * (.80 if self.view == "ball" else .62)
            c = c + (255 - c) * max(.8 * new, .6 * light)
            if self.view == "ball":
                b.line([p, X], c, 1.8 + 3 * new)
            else:
                grow = min(1, (k - self.at[j]) / 10)
                for q in range(j):
                    a = self.H[q][1:]
                    b.line([p, (p[0] + (a[0] - p[0]) * grow, p[1] + (a[1] - p[1]) * grow)], c, 1.1 + 2 * new)
        if n:
            b.balls([h[1:] for h in self.H[:n]], 5.5, self.col[:n] * .5 + 127)
        b.balls([X], 16, np.array([(255, 255, 255)]))
        self.ring(b)
        b.glow(.6)

    def notes(self, N):
        for j, (f, x, _) in enumerate(self.H):
            N.hit(f / FPS, x, .6 + .4 * j / len(self.H), j / len(self.H), True)


class Escape(Pure):
    label, name, thumb_at = "RINGS BROKEN", "The Ring Escape", .55

    def __init__(self, job):
        super().__init__(job)
        self.code, self.A, self.bound = job["code"], Arena("circle"), 475
        self.view = job["machine"].split(":")[1]
        self.rule = {"spin": "Find the *GAP*, break the ring. Can it get out?", "cross": "The rings turn *AGAINST* each other. Can the ball get out?"}[self.view]
        self.n = job["balls"]
        self.r = np.linspace(105, 462, self.n)
        best = None
        for k in range(24):
            rng = random.Random(job["sim"] + k)
            turn = [(1 if self.view == "spin" or j % 2 else -1) * rng.uniform(.55, 1.15) for j in range(self.n)]
            off = [rng.uniform(0, TAU) for _ in range(self.n)]
            gap = .30 + .02 * (self.v % 7) + .022 * k
            out = []

            def wall(x, y, t, turn=turn, off=off, gap=gap, out=out):
                j = len(out)
                if j >= self.n:
                    return None
                if math.hypot(x, y) > self.r[j] - 13:
                    d = (math.atan2(y, x) - off[j] - turn[j] * t + math.pi) % TAU - math.pi
                    if abs(d) < gap:
                        out.append((t, x, y))
                        return None
                return self.r[j]
            X, H = _fly(rng, 34, 1e9, lambda q: 13.0, 620.0, 560.0, .16, wall)
            end = out[-1][0] if len(out) == self.n else 99
            bad = abs(end - 19)
            if best is None or bad < best[0]:
                best = (bad, X, H, out, turn, off, gap)
            if bad < 2.5:
                break
        self.bad, self.X, self.H, self.out, self.turn, self.off, self.gap = best
        self.shown = min(len(self.X) - 1, int(self.out[-1][0] * FPS) + 26)
        self.length, self.total = self.shown + int(HOLD * FPS), self.n
        self.col = hue(np.arange(self.n) / self.n * .85 + self.rng.random(), .8)

    def eye(self, i):
        return self.X[min(max(0, i - 15), len(self.X) - 1):i + 16].mean(0)

    def count(self, i):
        return sum(o[0] * FPS <= i for o in self.out)

    def draw(self, b, i):
        k, age = min(i, self.shown), (i - self.shown) / FPS
        b.begin(trails=True)
        t = i / FPS
        for j in range(self.n):
            a0 = self.off[j] + self.turn[j] * min(t, self.out[j][0] if j < len(self.out) else t)
            u = t - self.out[j][0] if j < len(self.out) else -1
            if u < 0:
                a = np.linspace(a0 + self.gap, a0 + TAU - self.gap, 90)
                b.line(np.stack([self.r[j] * np.cos(a), self.r[j] * np.sin(a)], 1), self.col[j], (4, 7, 11, 15)[self.v % 4])
            elif u < .9:                                     # broken: the pieces fly out
                a = np.linspace(a0 + self.gap, a0 + TAU - self.gap, 64)
                R = self.r[j] + 330 * u * (1 + .4 * np.sin(a * 7 + j))
                p = np.stack([R * np.cos(a), R * np.sin(a) + 420 * u * u], 1)
                b.balls(p, max(.8, 6.5 * (1 - u / .9)), np.tile(self.col[j] * (1 - u / .9) + 0, (64, 1)), False)
        if age <= 0:
            b.balls([self.X[k]], 13, np.array([(255, 255, 255)]))
        else:
            d = np.array(self.X[self.shown])
            for j in range(self.n):                          # free: all rings come back as one wave of colour
                u = age * 1.1 - j * .035
                if 0 < u < 1:
                    cv2.circle(b.img, b.P((0, 0)).tolist(), int(470 * u ** .6 * b.S * B.ONE), B.bgr(self.col[j] * (1 - u ** 2)), max(1, int(9 * b.S * (1 - u) + 1)), cv2.LINE_AA, B.SHIFT)
            b.balls([d * (1 + 2.2 * age)], 13 * max(.1, 1 - age * .5), np.array([(255, 255, 255)]))
        b.glow(.8)

    def notes(self, N):
        for f, x, _ in self.H:
            N.hit(f / FPS, x if abs(x) < 500 else 0, .5, .3, False)
        for j, (t, x, _) in enumerate(self.out):
            N.hit(t, x, 1.0, .3 + .7 * j / self.n, True)


FORMS = {"grow": Grow, "strings": Strings, "escape": Escape, "fill": Fill, "swap": Swap, "cells": Cells, "shatter": Shatter, "spiral": Spiral, "ripple": Ripple}
WORDS = {"grow": r"grow|bigger|giant ball", "strings": r"string|line|connect", "escape": r"escape|\brings?\b|get out", "fill": r"\bballs?\b|laser|bounc|split|multipl|fill|black hole", "swap": r"swap|sort|colou?r wheel", "cells": r"\bcells?\b|divi|bacteria", "shatter": r"glass|shard|shatter|break|crack",
         "spiral": r"spiral|pendulum|swing|orbit|hypno", "ripple": r"rippl|wave|\bdrops?\b|water"}
START = {"grow": "1 BOUNCE", "strings": "1 STRING", "escape": "1 RING", "fill": "1 BALL", "swap": "1 SWAP", "cells": "1 CELL", "shatter": "4 SHARDS", "spiral": "1 TOUCH", "ripple": "1 DROP"}


def start(j):
    """how the scene begins, for the thumbnail and the title"""
    q = j["machine"].split(":")
    return START[q[0]] if q[0] != "shatter" else f"{q[2]} SHARDS"


def scene(j):
    use(j.get("style"))
    return FORMS[j["machine"].split(":")[0]](j)


def tune(j, rng):
    """fills in sim, speed ... -> (penalty, changes)"""
    f = j["machine"].split(":")
    if f[0] == "fill":
        q = build.tune(f[1], j["shape"], j["balls"], rng.randrange(1, 2 ** 31), j["goal"], 6 if j["balls"] < 6000 else 3)
        return q[0], dict(sim=q[1], speed=q[2])
    if f[0] == "escape":
        s = rng.randrange(1, 2 ** 31)
        return (0 if Escape(dict(j, sim=s)).bad < 5 else 9), dict(sim=s, speed=1.0)
    return 0, dict(sim=rng.randrange(1, 2 ** 31), speed={"cells": 19.0, "shatter": 1.0}.get(f[0], 1.0) * rng.uniform(.95, 1.1))


def ideas(rng, seen, like=()):
    """endless list of jobs: kinds well mixed, never the same kind twice in a row, what was used longest ago comes last"""
    pool = {"fill": [f"fill:{m}" for m in build.M if m != "propeller"], "swap": [f"swap:{k}:{v}" for k in Swap.rule_ for v in ("wheel", "spikes", "gap", "crown", "ring", "sun")], "cells": [f"cells:{v}" for v in ("mix", "two", "rainbow")], "shatter": [f"shatter:{k}:{v}" for k in (1, 2, 3) for v in (4, 6, 8)],
            "spiral": [f"spiral:{v}" for v in ("rings", "web", *(f"poly{k}" for k in POLY))], "grow": ["grow:glow", "grow:rings"], "strings": ["strings:ball", "strings:chain"], "escape": ["escape:spin", "escape:cross"], "ripple": [f"ripple:{v}:{f}" for v in ("rain", "ring", "heart", "walk") for f in ("round", "square")]}
    age = lambda m: max([i for i, u in enumerate(seen) if f"|{m}|" in u] or [-1])                                    # noqa: E731
    for k in pool:
        pool[k].sort(key=lambda m: (age(m), rng.random()))
    looks = sorted(["look_" + k for k in LOOKS] + ["circle", "heart", "hexagon", "egg", "shield", "cup", "diamond"], key=lambda s: (age(s), rng.random()))
    pats = sorted(PATTERNS, key=lambda s: (age_code(seen, s), rng.random()))
    n, last, mine = 0, None, set()
    weight = {"fill": 5.2, "swap": 1.5, "cells": .9, "shatter": .9, "spiral": 1.1, "ripple": .7, "grow": 1.0, "strings": .9, "escape": 1.0}
    for k in like:
        weight[k] = 9.0 / len(like)                          # about half of the scenes
    got = {k: rng.random() * .4 for k in pool}
    while True:
        k = min((q for q in pool if q != last or q == "fill" and n % 3), key=lambda q: got[q] / weight[q]) if n or not like else like[0]
        got[k] += 1
        m = pool[k].pop(0)
        pool[k].append(m)
        s = looks.pop(0) if k in ("fill", "cells") else "circle"
        if s != "circle" or k == "fill":
            looks.append(s)
        if k == "cells" and s not in ("circle", "egg", "hexagon", "heart", "look_drop", "look_apple"):
            s = "circle"
        was = {u: i for i, u in enumerate(seen)}
        old = lambda c: max(was.get(f"c|pure|{m}|{s}|pure|{c}", -1), 10 ** 6 * ((m, s, c) in mine))                 # noqa: E731
        L = pats if k in ("fill", "shatter") else [c + e for e in ("", "+1", "+2", "+3", "+4") for c in pats]
        c = min(L, key=lambda c: (old(c), L.index(c)))     # machine + shape + colours were never together before
        mine.add((m, s, c))
        pats.append(pats.pop(pats.index(c.partition("+")[0])))
        n, last = n + 1, k
        yield dict(machine=m, shape=s, code=c, balls={"fill": rng.randrange(3000, 7600, 7), "cells": rng.randrange(900, 1500), "shatter": rng.randrange(1000, 1500), "spiral": rng.choice([24, 32, 40, 48]), "escape": rng.randrange(14, 23)}.get(k, 1))


def age_code(seen, c):
    return max([i for i, u in enumerate(seen) if u.startswith("c|pure|") and u.endswith("|" + c)] or [-1])
