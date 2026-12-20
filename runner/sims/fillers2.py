"""More "until it is completely full" simulations: pouring, wall splits, ONE TRILLION, colour turf, layers."""
import math

import cv2
import numpy as np

from draw import hsv, hsv_arr
from fillers import NICE, PALETTES, Fill, rot
from pile import Vessel
from scenes import Sim, hx


# ====================================================================== pour into a shape
class Pour(Fill):
    key = "pour"
    weight = 1.2
    emoji = "🌈"
    shapes = ("heart", "bulb", "bottle", "star", "jar", "hexagon")
    glow_gain = 0.2
    thumb_start = 0.75

    def build(self):
        r = self.rng
        self.mode = str(r.choice(["rainbow", "layers"]))
        self.rb = float(r.uniform(6.2, 7.6) * (self.V.area / 4e5) ** 0.4)
        self.target = int(self.V.area * 0.80 / (math.pi * self.rb ** 2))
        self.P.e, self.V.e = 0.2, 0.2
        self.P.buoy, self.P.iters, self.P.g[1], self.P.calm = 0.05, 5, 480, 12.0
        self.acc, self.sent = 0.0, 0
        self.y0 = {"heart": -215, "star": -330, "hexagon": -360}.get(self.shape, -350)
        self.wd = {"star": 12, "bottle": 60, "bulb": 110, "jar": 170, "hexagon": 150, "heart": 60}[self.shape]
        self.nb = int(r.integers(5, 9))
        nice = NICE[self.shape]
        self.hook = str(r.choice([f"The flow gets *FASTER* and *FASTER*\nHow many balls *FILL* the {nice}?",
                                  f"How many rainbow balls\n*FIT* in this {nice}?"]))

    def paint(self, tag):
        u = np.asarray(tag) / self.target
        if self.mode == "rainbow":
            return hsv_arr(self.hue + u * 1.6, 0.86, 1.0)
        return self.pal[(u * self.nb).astype(int) % len(self.pal)]

    def update(self, dt):
        P, r = self.P, self.rng
        P.step(dt)
        if not self.live:
            return
        u = min(1.0, self.t / self.T)
        want = 1 + self.target * (math.exp(3.0 * u) - 1) / (math.exp(3.0) - 1) + max(0, self.t - self.T) * 90
        k = int(want) - self.sent
        if k > 0 and self.fullness < 0.985:
            k = min(k, 14)
            tag = self.sent + np.arange(k)
            x = np.stack([r.uniform(-self.wd, self.wd, k) * min(1, 0.25 + u), self.y0 + r.uniform(0, 30, k)], 1)
            P.add(x, np.stack([r.normal(0, 40, k), np.full(k, 200.0)], 1), self.rb * r.uniform(0.93, 1.07, k), self.paint(tag), tag)
            if (self.sent + k) // 12 != self.sent // 12 or self.sent < 30:
                self.note(float(x[0, 0]), 0.55, self.trk.mel.level(min(1.0, self.sent / self.target)))
            self.sent += k
        self._chk -= dt
        if self._chk <= 0:
            self._chk = 0.15
            self.fullness = self.V.full(P.x, P.r)
            if self.t > self.T:
                P.r *= 1.004
            if self.fullness > 0.975:
                self.finish(f"*{len(P):,}* BALLS - FULL!")

    def head(self, n):
        return f"{n:,} Balls Fill One {NICE[self.shape].title()}"


# ====================================================================== every wall hit splits
class WallSplit(Fill):
    key = "split"
    weight = 1.3
    emoji = "🤯"
    shapes = ("circle", "hexagon", "octagon", "diamond", "triangle")

    def build(self):
        r = self.rng
        self.V.e = 1.0
        self.P.e, self.P.calm, self.P.min_speed = 0.9, 1.4, 380
        self.k = int(r.choice([2, 2, 3]))
        self.omega = float(r.choice([0, 0, 0.35, -0.35]))
        self.ang = 0.0
        w = {2: "DOUBLES", 3: "TRIPLES"}[self.k]
        self.hook = str(r.choice([f"Every bounce *{w}* the balls\nuntil the {NICE[self.shape]} is *FULL*",
                                  f"1 ball. Every bounce *x{self.k}*\nHow many at the *END*?"]))
        self.start((40, -60), (300, 0))

    def machine(self, hits, dt):
        self.P.min_speed = 380 * max(0.0, 1 - 1.3 * self.fullness)
        gens = math.log(self.target) / math.log(self.k)
        for b, m, imp in hits:
            self.split(m, self.k, kick=140, cool=0.75 * self.T / gens)

    def head(self, n):
        return f"Every Bounce {'Doubles' if self.k == 2 else 'Triples'} It: 1 to {n:,}"


# ====================================================================== x2 until one trillion
class Trillion(Sim):
    """one ball: every bounce doubles the number on it and makes it bigger, until it fills the whole arena"""
    key = "trillion"
    weight = 1.5
    emoji = "😱"
    glow_gain = 0.3
    thumb_start = 0.15
    substeps = 6
    GOALS = {30: ("A BILLION", "1 BILLION"), 40: ("A TRILLION", "1 TRILLION"), 50: ("A QUADRILLION", "1 QUADRILLION")}

    def setup(self):
        r = self.rng
        self.gens = int(r.choice([30, 40, 40, 40, 50]))
        self.shape = str(r.choice(["circle", "circle", "hexagon", "octagon"]))
        self.V = Vessel(self.shape, e=1.0)
        self.Rin = {"circle": 398.0, "hexagon": 346.0, "octagon": 371.0}[self.shape]
        self.n, self.rad = 0, 26.0
        self.x = np.array([r.uniform(-60, 60), -150.0])
        a = r.uniform(0.3, 1.2)
        self.v = np.array([math.cos(a), math.sin(a)]) * 560
        self.pal = PALETTES[int(r.integers(len(PALETTES)))]
        self.T = float(r.uniform(21, 26))
        self.max_t = self.T + 6
        self.rings, self.ghost, self.last = [], [], 0.0
        self.pulse = 0.0
        self.hook = str(r.choice([f"Every bounce *DOUBLES* the number\nCan it reach *{self.GOALS[self.gens][0]}*?",
                                  f"1 x 2 x 2 x 2 x 2 ...\nHow fast is *{self.GOALS[self.gens][0]}*?"]))
        self.headline = f"1 Doubles To {self.GOALS[self.gens][1].title()}"
        self.thumb = self.GOALS[self.gens][1]

    def update(self, dt):
        self.pulse *= max(0.0, 1 - 6 * dt)
        if not self.live:
            self.rad += (self.Rin - self.rad) * min(1, 8 * dt)
            self.x += (0 - self.x) * min(1, 8 * dt)
            return
        self.v[1] += 320 * dt
        room = max(20.0, self.Rin - self.rad)
        # one bounce every T/gens seconds on average -> speed follows the room that is left
        left = self.gens - self.n
        sp = np.clip(1.55 * room / max(0.1, (self.T - self.t) / max(1, left)), 240, 1500)
        q = np.linalg.norm(self.v) + 1e-9
        self.v *= 1 + (sp / q - 1) * min(1, 5 * dt)
        self.x += self.v * dt
        m, n, dep = self.V.touch(self.x[None], np.array([self.rad]))
        if len(m):
            self.x += n[0] * dep[0]
            vn = float(self.v @ n[0])
            if vn < 0:
                self.v = rot(self.v - 2 * vn * n[0], self.rng.normal(0, 0.32))
                if self.v @ n[0] < 80:
                    self.v += n[0] * 160
                if self.t - self.last > 0.09:
                    self.last = self.t
                    self.n += 1
                    u = self.n / self.gens
                    self.rad = 26 + (self.Rin - 27) * u ** 1.25
                    self.pulse = 1.0
                    self.note(float(self.x[0]), 0.9, self.trk.mel.level(u))
                    p = self.x - n[0] * self.rad
                    self.fx.burst(np.repeat(p[None], 16, 0), self.col(self.n), speed=420, r=4.5, life=0.6, rng=self.rng)
                    if self.n >= self.gens:
                        self.finish("")                         # the number itself is the finale
        self.ghost.append((self.x.copy(), self.rad, self.n))
        self.ghost = self.ghost[-60:]

    def timeout(self):
        self.n = self.gens
        self.finish("")

    def col(self, k):
        return self.pal[k % len(self.pal)]

    def draw(self, cv):
        cv.poly(self.V.pts, (9, 11, 17), fill=True)
        if self.live:
            for i, (x, r, n) in enumerate(self.ghost[::6]):     # motion trail
                c = self.col(n)
                cv.circle(x, r * (0.6 + 0.04 * i), tuple(int(v * (0.05 + 0.035 * i)) for v in c))
        R = self.rad * (1 + 0.04 * self.pulse if self.live else 1)
        k = self.n
        rings = min(k + 1, 1 + int(R / 13))                      # every doubling leaves a ring inside: it becomes a target of colours
        for i in range(rings):
            f = 1 - i / rings
            c = self.col(k - i)
            cv.circle(self.x, R * f, c)
        cv.circle(self.x, R, (255, 255, 255), 4)
        s = f"{2 ** k:,}"
        size = float(np.clip(1.75 * R / max(1.6, len(s) * 0.56), 15, 130))
        cv.label(s, self.x, size)
        cv.poly(self.V.pts, hsv(self.hue, 0.5, 1.0), 8)

    def counter(self):
        v = 2 ** self.n
        for lim, word in ((10 ** 15, "quadrillion"), (10 ** 12, "trillion"), (10 ** 9, "billion"), (10 ** 6, "million")):
            if v >= lim:
                return f"Bounces: {self.n}\n*{v / lim:.4g}*\n{word}"
        return f"Bounces: {self.n}\n*{v:,}*"

    def thumb_words(self):
        return "1 BALL", self.GOALS[self.gens][1]


# ====================================================================== four balls paint their land
class Turf(Sim):
    key = "turf"
    weight = 1.2
    emoji = "⚔️"
    glow_gain = 0.15
    thumb_start = 1.4
    substeps = 5
    Q = 1.5
    NAMES = {(255, 45, 85): "RED", (255, 200, 20): "YELLOW", (30, 130, 255): "BLUE", (40, 215, 90): "GREEN",
             (185, 70, 255): "PURPLE", (255, 120, 20): "ORANGE"}

    def setup(self):
        r = self.rng
        self.shape = str(r.choice(["circle", "box", "hexagon", "octagon"]))
        self.V = Vessel(self.shape, e=1.0)
        cols = list(self.NAMES)
        self.k = int(r.choice([3, 4, 4]))
        self.cols = [cols[i] for i in r.permutation(len(cols))[:self.k]]
        n = int(2 * self.V.H * self.Q)
        self.owner = np.zeros((n, n), np.uint8)
        self.inside = cv2.resize(self.V.mask.astype(np.uint8), (n, n), interpolation=cv2.INTER_NEAREST) > 0
        a = r.uniform(0, 6.28) + np.arange(self.k) * 2 * math.pi / self.k
        self.x = np.stack([np.cos(a), np.sin(a)], 1) * 200
        b = r.uniform(0, 6.28, self.k)
        self.v = np.stack([np.cos(b), np.sin(b)], 1)
        self.r = np.full(self.k, 20.0)
        self.T = float(r.uniform(22, 27))
        self.max_t = self.T + 10
        self.share = np.zeros(self.k)
        self._c = 0
        self.hook = str(r.choice([f"*{self.k}* colors, one arena\nEvery bounce makes them *BIGGER*",
                                  "They paint until nothing is left\nWhich color *WINS*?"]))
        self.headline = f"{self.k} Colors Fight For One Arena"
        self.thumb = "WHO WINS?"

    def update(self, dt):
        if not self.live:
            return
        sp = 560 + 10 * self.t
        self.x += self.v * sp * dt
        m, n, dep = self.V.touch(self.x, self.r * 0.9)
        for q, i in enumerate(m):
            self.x[i] += n[q] * dep[q]
            vn = float(self.v[i] @ n[q])
            if vn < 0:
                w = rot(self.v[i] - 2 * vn * n[q], self.rng.normal(0, 0.3))
                if w @ n[q] < 0.15:
                    w = w + n[q] * 0.4
                self.v[i] = w / np.linalg.norm(w)
                self.r[i] = min(75, self.r[i] + self.rng.uniform(0.5, 2.6))
                self.note(float(self.x[i, 0]), 0.6)
        for i in range(self.k):                                 # they bounce off each other too
            for j in range(i):
                d = self.x[i] - self.x[j]
                q = np.linalg.norm(d) + 1e-9
                if q < self.r[i] + self.r[j] and (self.v[i] - self.v[j]) @ d < 0:
                    u = d / q
                    for a, s in ((i, 1), (j, -1)):
                        w = self.v[a] + u * s * 1.4
                        self.v[a] = w / np.linalg.norm(w)
                    self.fx.burst((self.x[i] + self.x[j]) / 2, (255, 255, 255), n=14, speed=300, r=3, life=0.4, rng=self.rng)
                    self.sound("pop", float(self.x[i, 0]), 0.4)
        for i in range(self.k):
            c = ((self.x[i] + self.V.H) * self.Q * 16).astype(int)
            cv2.circle(self.owner, (int(c[0]), int(c[1])), int(self.r[i] * self.Q * 16), i + 1, -1, cv2.LINE_8, 4)
        self._c += 1
        if self._c % 10 == 0:
            cnt = np.bincount(self.owner[self.inside][::7], minlength=self.k + 1)
            self.share = cnt[1:] / cnt.sum()
            full = cnt[0] / cnt.sum()
            if self.t > self.T * 0.7:
                self.r += 0.35
            if full < 0.002 and self.t > self.T * 0.75:
                self.done()

    def done(self):
        free = (self.owner == 0) & self.inside
        if free.any():                                          # specks nobody reached go to the leader
            self.owner[free] = int(self.share.argmax()) + 1
        w = int(self.share.argmax())
        self.share /= self.share.sum()
        c = self.cols[w]
        self.finish("{" + hx(c) + "}" + f"{self.NAMES[c]} WINS!" + "{}")

    timeout = done

    def draw(self, cv):
        cv.poly(self.V.pts, (9, 11, 17), fill=True)
        lut = np.zeros((256, 3), np.uint8)
        for i, c in enumerate(self.cols):
            lut[i + 1] = [int(v * 0.86) for v in c]
        cv.texture(lut[self.owner], self.V.H, self.V.pts)
        for i, c in enumerate(self.cols):
            cv.circle(self.x[i], self.r[i], c)
            cv.circle(self.x[i], self.r[i], (255, 255, 255), 5)
        cv.poly(self.V.pts, (255, 255, 255), 8)

    def counter(self):
        o = np.argsort(-self.share)
        return "\n".join("{" + hx(self.cols[i]) + "}" + f"{self.share[i] * 100:.0f}%" + "{}" for i in o)

    def thumb_words(self):
        w = int(self.share.argmax())
        return f"{self.k} COLORS", f"{self.NAMES[self.cols[w]]} {self.share[w] * 100:.0f}%"


# ====================================================================== layers close in
class Layers(Sim):
    key = "layers"
    weight = 1.3
    emoji = "🎯"
    glow_gain = 0.2
    thumb_start = 0.1
    substeps = 6

    def setup(self):
        r = self.rng
        self.N = int(r.choice([60, 80, 100, 120]))
        self.shape = str(r.choice(["circle", "hexagon", "octagon", "box", "triangle", "diamond"]))
        self.V = Vessel(self.shape, e=1.0)
        self.c = np.array([0.0, 130.0]) if self.shape == "triangle" else np.zeros(2)
        self.sd0 = float(self.V.at(self.c[None])[0][0])         # inner radius of the shape
        self.twist = float(r.choice([0, 0, 0.0])) if self.shape != "circle" else 0.0
        self.n, self.T = 0, float(r.uniform(20, 25))
        self.max_t = self.T + 8
        self.x = self.c + r.uniform(-40, 40, 2)
        a = r.uniform(0, 6.28)
        self.v = np.array([math.cos(a), math.sin(a)]) * 500
        self.step = float(r.uniform(0.015, 0.05))
        self.mono = r.random() < 0.35                           # two-tone bands or a full rainbow
        self.rb, self.last = 17.0, 0.0
        w = NICE[self.shape]
        self.hook = str(r.choice([f"Every bounce adds a *LAYER*\nCan {self.N} layers *FILL* the {w}?",
                                  f"*{self.N}* layers close in\nNo way *OUT*"]))
        self.headline = f"{self.N} Layers Fill The {w.title()}"
        self.thumb = f"{self.N} LAYERS"

    def scale(self, n):
        return 1 - (n / self.N) ** 0.92

    def col(self, i):
        if self.mono:
            return hsv(self.hue + (0.12 if i % 2 else 0) + 0.004 * i, 0.9, 1.0 if i % 2 else 0.75)
        return hsv(self.hue + i * self.step, 0.88, 1.0)

    def update(self, dt):
        if not self.live:
            return
        f = self.scale(self.n)
        rb = min(self.rb, self.sd0 * f * 0.55)
        room = max(6.0, self.sd0 * f - rb)
        gap = max(0.03, (self.T - self.t) / max(1, self.N - self.n))
        sp = float(np.clip(1.5 * room / gap, 160, 1500))
        self.v *= sp / (np.linalg.norm(self.v) + 1e-9)
        self.x += self.v * dt
        p = self.c + (self.x - self.c) / max(f, 1e-3)           # same shape, smaller: test in the big one
        m, n, dep = self.V.touch(p[None], np.array([rb / max(f, 1e-3)]))
        if len(m):
            self.x += n[0] * dep[0] * f
            vn = float(self.v @ n[0])
            if vn < 0:
                self.v = rot(self.v - 2 * vn * n[0], self.rng.normal(0, 0.25))
                if self.v @ n[0] < 0.2 * sp:
                    self.v += n[0] * 0.4 * sp
                k = max(1, int(self.N * min(1.0, self.t / self.T)) - self.n) if self.n > 8 else 1
                self.n = min(self.N, self.n + min(k, 3))
                self.note(float(self.x[0]), 0.8, self.trk.mel.level(self.n / self.N))
                if self.n >= self.N:
                    self.finish(f"*{self.N}* LAYERS - FULL!")

    def timeout(self):
        self.n = self.N
        self.finish(f"*{self.N}* LAYERS - FULL!")

    def draw(self, cv):
        for i in range(self.n + 1):
            f = self.scale(i)
            if f <= 0:
                break
            cv.poly(self.c + (self.V.pts - self.c) * f, self.col(i) if i < self.n else (9, 11, 17), fill=True)
        if self.live:
            f = self.scale(self.n)
            r = min(self.rb, self.sd0 * f * 0.55)
            cv.circle(self.x, r, (255, 255, 255))
            cv.poly(self.c + (self.V.pts - self.c) * f, (255, 255, 255), 3)
        cv.poly(self.V.pts, (255, 255, 255), 6)

    def counter(self):
        return f"Layers\n*{self.n}*"

    def thumb_words(self):
        return "1 LAYER" if self.n else "0 LAYERS", f"{self.N} LAYERS"


FILLERS2 = (Pour, WallSplit, Trillion, Turf, Layers)
