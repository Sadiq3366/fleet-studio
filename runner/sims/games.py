"""New game mechanics: each one is its own kind of physics, not a container that fills up.

  core   - a ball bounces through rotating rings with gaps to reach the CORE; every bounce is faster
  shell  - a ball cracks its way out of a thick shell; every hit cracks the stone, every bounce is faster
  paint  - two teams paint the wall; landing on your own colour makes a copy, landing on theirs steals it
  stamp  - every bounce leaves a copy of the ball and the ball gets smaller: a mosaic until it is tiny
  rotor  - every hit on the rotor adds an arm and spins it faster, until it is a full flower
  fire   - fire spreads over a field, every water drop that hits fire splits in two: who wins?

They are written like the stories (key  st|template|part|...), so memory, planning and rendering treat them the same.
"""
import math

import numpy as np

import stories
from draw import hsv
from stories import Story, a_, color, material, word

TAU = 2 * math.pi


def _cols(h0, h1, n, s=.8, v=1.0):
    return [hsv((h0 + (h1 - h0) * k / max(1, n - 1)) % 1, s, v) for k in range(n)]


def _dim(c, f):
    return tuple(int(v * f) for v in c)


HEROES = ["ball", "smiley", "cat", "frog", "penguin", "chick", "ghost", "bee", "fish", "duck", "eye", "virus", "crab", "mouse"]


# ====================================================================== core: reach the centre
class Core(Story):
    """st|core|hero|rings|look"""
    emoji = "🎯"
    family = "escape"
    LOOK = {"neon": (.50, .95), "fire": (.98, 1.14), "ice": (.48, .70), "candy": (.80, 1.05), "toxic": (.20, .40)}

    @classmethod
    def variants(cls):
        return [(h, n, c) for h in HEROES for n in ("6", "8", "10") for c in cls.LOOK]

    def setup(self):
        r = self.rng
        self.h, self.N, self.look = self.p[0], int(self.p[1]), self.p[2]
        self.trk.material(material(self.h))
        self.core = 46.0
        self.R = list(np.linspace(392, 92, self.N))
        self.cur = 0                                            # the ball is inside ring cur, outside ring cur+1
        self.gap = .52 if self.N == 6 else .46
        self.ang = list(r.uniform(0, TAU, self.N))
        self.om = [float((-1) ** k * r.uniform(.55, 1.0)) for k in range(self.N)]
        h0, h1 = self.LOOK[self.look]
        self.col = _cols(h0, h1, self.N, .75, 1)
        self.r = 15.0
        a = r.uniform(0, TAU)
        self.x = np.array([math.cos(a), math.sin(a)]) * (self.R[0] + self.R[1]) / 2
        self.sp = 380.0
        self.v = np.array([-math.sin(a), math.cos(a)]) * self.sp * r.choice([-1, 1])
        self.v = self.v + np.array([math.cos(a), math.sin(a)]) * 120
        self.bounces, self.trail = 0, []
        self.hook = f"Every bounce makes it *FASTER*\nCan it reach the *CORE*?"
        self.max_t = 38
        self.accent = self.col[-1]

    def update(self, dt):
        self.ang = [a + o * dt for a, o in zip(self.ang, self.om)]
        self.x = self.x + self.v * dt
        self.trail = (self.trail + [self.x.copy()])[-26:]
        if not self.live:
            return
        q = float(np.linalg.norm(self.x))
        u = self.x / (q + 1e-9)
        hit = False
        Ro = self.R[self.cur]
        if q > Ro - self.r:                                     # outer ring: always closed for us
            self.x = u * (Ro - self.r)
            if self.v @ u > 0:
                self.v = self.v - 2 * (self.v @ u) * u
                hit = True
        if self.cur + 1 < self.N:
            Ri = self.R[self.cur + 1]
            da = abs((math.atan2(u[1], u[0]) - self.ang[self.cur + 1] + math.pi) % TAU - math.pi)
            open_ = da < self.gap / 2 - self.r / Ri * .7
            if q < Ri + self.r and not open_ and q > Ri - self.r:
                self.x = u * (Ri + self.r)
                if self.v @ u < 0:
                    self.v = self.v - 2 * (self.v @ u) * u
                    hit = True
            elif q < Ri - self.r * 1.2:                         # through the gap: the ring behind breaks
                self.boom(Ro * u, self.col[self.cur], n=70, speed=420, r=5, gain=.6, kind="glassbreak", shake=.45)
                for k in range(24):
                    a = k / 24 * TAU
                    self.fx.burst(Ro * np.array([math.cos(a), math.sin(a)]), self.col[self.cur], n=3, speed=200, r=4, life=.7, rng=self.rng)
                self.cur += 1
                self.note(self.x[0], .9, self.trk.mel.level(self.cur / self.N))
        elif q < self.core + self.r:
            self.boom(self.x, self.accent, n=160, speed=700, r=7, gain=.9, kind="boom", shake=1.0)
            self.finish("*CORE* REACHED!")
            self.v *= 0
        if hit:
            self.bounces += 1
            self.sp = min(1700.0, self.sp * 1.035)
            a = self.rng.normal(0, .12)
            c, s = math.cos(a), math.sin(a)
            self.v = np.array([c * self.v[0] - s * self.v[1], s * self.v[0] + c * self.v[1]])
            self.v = self.v / (np.linalg.norm(self.v) + 1e-9) * self.sp
            self.note(self.x[0], .55 + .3 * min(1, self.sp / 1500))

    def timeout(self):
        self.finish(f"*{self.N - self.cur - 1}* RINGS LEFT...")

    def draw(self, cv):
        cv.circle((0, 0), 398, (7, 8, 16))
        for k in range(self.cur, self.N):
            c = self.col[k]
            g = self.gap if k else 0
            a0 = self.ang[k] + g / 2
            for w, f in ((16, .28), (7, 1)):
                if k == self.cur:
                    cv.circle((0, 0), self.R[k], _dim(c, f), w)
                else:
                    cv.arc((0, 0), self.R[k], a0, a0 + TAU - g, _dim(c, f), w)
        pul = 1 + .08 * math.sin(self.t * 7)
        cv.circle((0, 0), self.core * pul + 10, _dim(self.accent, .35))
        cv.circle((0, 0), self.core * pul, self.accent)
        cv.circle((0, 0), self.core * .45, (255, 255, 255))
        if self.live or self.t - (self.done_at or 0) < .1:
            cv.trail(np.array(self.trail), (255, 255, 255), 5)
            self.put(cv, self.h, self.x, self.r * 1.25, col=(255, 230, 80) if self.h == "ball" else None)

    def counter(self):
        return f"Rings left\n*{self.N - self.cur - 1}*\nSpeed {self.sp / 380:.1f}x"

    def thumb_ready(self):
        return self.cur >= self.N - 2

    def thumb_words(self):
        return f"{self.N} RINGS", "CORE!"

    def info(self):
        self.headline = f"Can {a_(self.h).title()} Break {self.N} Rings To Reach The Core?"
        return super().info()


# ====================================================================== shell: crack your way out
class Shell(Story):
    """st|shell|hero|stone|layers"""
    emoji = "💎"
    family = "break"
    STONE = {"geode": ((150, 80, 230), (70, 30, 120), "glass"), "ice": ((140, 220, 255), (40, 90, 150), "glass"),
             "lava": ((255, 120, 40), (110, 30, 10), "stone"), "gold": ((255, 205, 60), (120, 80, 10), "metal"),
             "candy": ((255, 110, 190), (120, 30, 90), "glass"), "emerald": ((60, 230, 140), (10, 90, 50), "glass")}

    @classmethod
    def variants(cls):
        return [(h, s, n) for h in HEROES for s in cls.STONE for n in ("3", "4")]

    def setup(self):
        r = self.rng
        self.h, self.st, self.L = self.p[0], self.p[1], int(self.p[2])
        self.hi, self.lo, mat = self.STONE[self.st]
        self.trk.material(mat)
        self.accent = self.hi
        self.R0, self.R1 = 205.0, 392.0
        self.th = (self.R1 - self.R0) / self.L
        self.S = 30
        self.hp0 = 2
        self.hp = np.full((self.L, self.S), self.hp0, int)
        self.rot = r.uniform(0, TAU)
        self.r = 17.0
        a = r.uniform(0, TAU)
        self.sp = 520.0
        self.x = np.zeros(2)
        self.v = np.array([math.cos(a), math.sin(a)]) * self.sp
        self.hits, self.trail = 0, []
        self.cr = {}                                            # crack lines of a tile
        self.hook = f"Every bounce *CRACKS* the {self.st if self.st != 'geode' else 'crystal'}\nCan it break *FREE*?"
        self.max_t = 38
        self.out = False

    def tile(self, p):
        q = math.hypot(*p)
        k = int((q - self.R0) // self.th)
        if k < 0 or k >= self.L:
            return None
        s = int(((math.atan2(p[1], p[0]) - self.rot) % TAU) / TAU * self.S) % self.S
        return k, s

    def update(self, dt):
        self.x = self.x + self.v * dt
        self.trail = (self.trail + [self.x.copy()])[-22:]
        if self.out:
            if self.live and np.linalg.norm(self.x) > 470:
                self.finish(f"FREE AFTER *{self.hits}* HITS!")
            return
        if np.linalg.norm(self.x) > self.R1 + self.r:
            self.out = True
            self.boom(self.x, self.hi, n=90, speed=600, r=6, gain=.8, kind="glassbreak", shake=.8)
            return
        best = None
        for k in range(10):
            a = k / 10 * TAU
            d = np.array([math.cos(a), math.sin(a)])
            if d @ self.v <= 0:
                continue
            t = self.tile(self.x + d * self.r)
            if t and self.hp[t] > 0:
                if best is None or d @ self.v > best[0] @ self.v:
                    best = (d, t)
        if best is None:
            return
        d, t = best
        self.v = self.v - 2 * (self.v @ d) * d
        self.x = self.x - d * 2
        self.hits += 1
        self.hp[t] -= 1
        for ds in (-1, 1):                                      # the crack runs sideways
            n = (t[0], (t[1] + ds) % self.S)
            if self.hp[n] > 1 and self.rng.random() < .35:
                self.hp[n] -= 1
        if self.hp[t] <= 0:
            c = self.centre(*t)
            self.boom(c, self.hi, n=24, speed=330, r=5, gain=.45, kind="glassbreak", shake=.25)
        else:
            self.trk.tok(self.t, .55, self.pan(self.x[0]))
        self.cr.setdefault(t, self.rng.uniform(-1, 1, (3, 2)))
        self.note(self.x[0], .5 + .4 * min(1, self.sp / 2000), self.trk.mel.level(self.broken()))
        self.sp = min(2300.0, self.sp * 1.03)
        a = self.rng.normal(0, .15)
        c, s = math.cos(a), math.sin(a)
        self.v = np.array([c * self.v[0] - s * self.v[1], s * self.v[0] + c * self.v[1]])
        self.v = self.v / np.linalg.norm(self.v) * self.sp

    def broken(self):
        return float((self.hp <= 0).mean())

    def centre(self, k, s):
        a = self.rot + (s + .5) / self.S * TAU
        q = self.R0 + (k + .5) * self.th
        return np.array([math.cos(a), math.sin(a)]) * q

    def timeout(self):
        self.finish(f"*{int(self.broken() * 100)}%* CRACKED...")

    def draw(self, cv):
        cv.circle((0, 0), self.R0, (5, 5, 10))
        for k in range(self.L):
            for s in range(self.S):
                h = self.hp[k, s]
                if h <= 0:
                    continue
                a0, a1 = self.rot + s / self.S * TAU, self.rot + (s + 1) / self.S * TAU
                q0, q1 = self.R0 + k * self.th, self.R0 + (k + 1) * self.th
                A = np.linspace(a0, a1, 6)
                pts = np.concatenate([np.stack([np.cos(A), np.sin(A)], 1) * q0, np.stack([np.cos(A[::-1]), np.sin(A[::-1])], 1) * q1])
                f = (k + 1) / self.L
                c = tuple(int(self.lo[i] + (self.hi[i] - self.lo[i]) * (1 - .6 * f)) for i in range(3))
                cv.poly(pts, c if h == self.hp0 else _dim(c, .7), fill=True)
                cv.poly(pts, _dim(self.lo, .55), 2)
                if h < self.hp0:
                    m = self.centre(k, s)
                    for w in self.cr.get((k, s), ()):
                        cv.line(m, m + w * self.th * .55, (255, 255, 255), 2)
        cv.circle((0, 0), self.R0, _dim(self.hi, .9), 3)
        cv.trail(np.array(self.trail), (255, 255, 255), 5)
        self.put(cv, self.h, self.x, self.r * 1.25, col=(255, 240, 120) if self.h == "ball" else None)

    def counter(self):
        return f"Cracked\n*{int(self.broken() * 100)}%*\nSpeed {self.sp / 520:.1f}x"

    def thumb_ready(self):
        return self.broken() > .45

    def thumb_words(self):
        return "0% CRACKED", f"{int(self.broken() * 100)}% CRACKED"

    def info(self):
        self.headline = f"{a_(self.h).title()} Breaks Out Of A {self.st.title()} Shell"
        return super().info()


# ====================================================================== paint war: steal the wall
class Paint(Story):
    """st|paint|teamA|teamB|segments"""
    emoji = "🎨"
    family = "territory"
    PAIRS = [("cat", "mouse"), ("fish", "shark"), ("bee", "flower"), ("ghost", "pumpkin"), ("penguin", "snowman"), ("frog", "duck"),
             ("smiley", "virus"), ("apple", "strawberry"), ("chick", "egg"), ("crab", "fish"), ("donut", "cookie"), ("earth", "moon")]

    @classmethod
    def variants(cls):
        ok = [(a, b) for a, b in cls.PAIRS if all(x in stories.cast.CAST or x in stories.things.OBJECTS for x in (a, b))]
        return [(a, b, n) for a, b in ok for n in ("60", "90", "120")]

    def setup(self):
        r = self.rng
        self.A, self.B, self.M = self.p[0], self.p[1], int(self.p[2])
        self.trk.material("rubber")
        ca, cb = color(self.A), color(self.B)
        if sum(abs(x - y) for x, y in zip(ca, cb)) < 160:
            cb = tuple(255 - v for v in ca)
        self.cc = [ca, cb]
        self.seg = np.full(self.M, -1)
        self.x = np.array([[-80.0, -100.0], [80.0, -100.0]])
        self.v = np.array([[-260.0, 0.0], [260.0, 0.0]])
        self.team = np.array([0, 1])
        self.cap = 140
        self.rad = 19.0
        self.g = 520.0
        self.hook = f"*{word(self.A, 2).upper()}* vs *{word(self.B, 2).upper()}*\nOwn colour = *COPY*, theirs = *STEAL*"
        self.max_t = 34
        self.win = None
        self.cool = np.zeros(2)

    def update(self, dt):
        r = self.rng
        self.v[:, 1] += self.g * dt
        self.x = self.x + self.v * dt
        q = np.hypot(*self.x.T)
        m = np.nonzero(q > 392 - self.rad)[0]
        self.cool = self.cool - dt if len(self.cool) == len(self.x) else np.zeros(len(self.x))
        born = []
        for i in m:
            u = self.x[i] / q[i]
            self.x[i] = u * (392 - self.rad)
            vn = self.v[i] @ u
            if vn <= 0:
                continue
            self.v[i] -= 2 * vn * u
            sp = np.linalg.norm(self.v[i])
            if sp < 560:                                       # the wall gives energy back: nobody comes to rest
                self.v[i] *= 560 / (sp + 1e-9)
            a = r.normal(0, .25)
            c, s = math.cos(a), math.sin(a)
            self.v[i] = [c * self.v[i, 0] - s * self.v[i, 1], s * self.v[i, 0] + c * self.v[i, 1]]
            if not self.live:
                continue
            k = int((math.atan2(u[1], u[0]) % TAU) / TAU * self.M) % self.M
            t = self.team[i]
            if self.seg[k] == t and len(self.x) + len(born) < self.cap and self.cool[i] <= 0:
                born.append((self.x[i] - u * 20, self.v[i] * [1, .8] + r.normal(0, 80, 2), t))
                self.cool[i] = .35
                self.note(self.x[i, 0], .7)
            else:
                if self.seg[k] == 1 - t:
                    self.trk.tok(self.t, .6, self.pan(self.x[i, 0]))
                self.seg[k] = t
                if self.seg[(k + 1) % self.M] == -1:
                    self.seg[(k + 1) % self.M] = t
                self.note(self.x[i, 0], .45)
        for p, v, t in born:
            self.x = np.vstack([self.x, p])
            self.v = np.vstack([self.v, v])
            self.team = np.append(self.team, t)
            self.cool = np.append(self.cool, .35)
        if self.live:
            s = [(self.seg == t).sum() for t in (0, 1)]
            for t in (0, 1):
                if s[t] == self.M:
                    self.win = t
                    self.boom((0, 0), self.cc[t], n=120, speed=600, r=6, gain=.8, kind="win", shake=.6)
                    self.finish(f"*{word((self.A, self.B)[t], 2).upper()}* WIN!", sound=None)

    def share(self):
        return [(self.seg == t).mean() for t in (0, 1)]

    def timeout(self):
        a, b = self.share()
        t = 0 if a >= b else 1
        self.win = t
        self.finish(f"*{word((self.A, self.B)[t], 2).upper()}* WIN {int(100 * max(a, b))}%")

    def draw(self, cv):
        cv.circle((0, 0), 396, (8, 9, 16))
        w = TAU / self.M
        for k in range(self.M):
            c = (60, 60, 70) if self.seg[k] < 0 else self.cc[self.seg[k]]
            cv.arc((0, 0), 404, k * w + .004, (k + 1) * w - .004, _dim(c, .35), 22)
            cv.arc((0, 0), 404, k * w + .004, (k + 1) * w - .004, c, 11)
        for i in range(len(self.x)):
            t = self.team[i]
            self.put(cv, (self.A, self.B)[t], self.x[i], self.rad * 1.15, flip=self.v[i, 0] < 0)

    def counter(self):
        a, b = self.share()
        return f"{word(self.A, 2).title()}\n*{int(a * 100)}%*\n{word(self.B, 2).title()}\n*{int(b * 100)}%*"

    def thumb_ready(self):
        return max(self.share()) > .8

    def thumb_words(self):
        w = self.win if self.win is not None else int(np.argmax(self.share()))
        return f"{word(self.A, 1).upper()} VS {word(self.B, 1).upper()}", f"{word((self.A, self.B)[w], 2).upper()} WIN"

    def info(self):
        self.headline = f"{word(self.A, 2).title()} vs {word(self.B, 2).title()}: Who Paints The Wall?"
        return super().info()


# ====================================================================== stamp: smaller and smaller
class Stamp(Story):
    """st|stamp|shape|palette"""
    emoji = "🔵"
    family = "pattern"
    SHAPE = ["circle", "square", "hexagon", "triangle"]
    PAL = {"rainbow": (0, 1), "sunset": (.95, 1.17), "ocean": (.45, .72), "candy": (.78, 1.05), "forest": (.18, .42)}

    @classmethod
    def variants(cls):
        return [(s, p, k) for s in cls.SHAPE for p in cls.PAL for k in ("97", "98")]

    def setup(self):
        r = self.rng
        self.sh, self.pal, self.k = self.p[0], self.p[1], int(self.p[2]) / 100
        self.trk.material("glass")
        n = {"circle": 72, "square": 4, "hexagon": 6, "triangle": 3, "pentagon": 5, "octagon": 8}[self.sh]
        a0 = {"square": math.pi / 4, "triangle": -math.pi / 2, "pentagon": -math.pi / 2, "octagon": math.pi / 8}.get(self.sh, 0)
        R = {"circle": 395, "square": 520, "hexagon": 420, "triangle": 520, "pentagon": 430, "octagon": 405}[self.sh]
        A = a0 + np.arange(n) / n * TAU
        self.poly = np.stack([np.cos(A), np.sin(A)], 1) * R
        if self.sh == "triangle":
            self.poly[:, 1] += 110
        if self.sh == "square":
            self.poly = np.clip(self.poly, -385, 385)
        self.r = 66.0 if self.sh != "triangle" else 58.0
        self.x = np.array([0.0, 40.0 if self.sh == "triangle" else 0.0])
        a = r.uniform(0, TAU)
        self.sp = 620.0
        self.v = np.array([math.cos(a), math.sin(a)]) * self.sp
        self.st = np.zeros((0, 2))
        self.sr = np.zeros(0)
        self.sc = []
        self.free = True
        h0, h1 = self.PAL[self.pal]
        self.h0, self.h1 = h0, h1
        self.hook = "Every bounce leaves a *COPY*\nand the ball gets *SMALLER*"
        self.max_t = 40
        self.accent = hsv(h0 % 1, .7, 1)

    def colr(self, k):
        f = (k % 24) / 24 if self.pal == "rainbow" else math.log(66 / max(self.r, 1)) / math.log(66 / 4)
        return hsv((self.h0 + (self.h1 - self.h0) * f) % 1, .78, 1)

    def walls(self):
        P = self.poly
        return P, np.roll(P, -1, 0)

    def update(self, dt):
        self.x = self.x + self.v * dt
        if not self.live:
            return
        hit = None
        A, B = self.walls()
        AB = B - A
        t = np.clip(((self.x - A) * AB).sum(1) / (AB * AB).sum(1), 0, 1)
        C = A + AB * t[:, None]
        d = np.hypot(*(self.x - C).T)
        j = int(d.argmin())
        inside = self.inside(self.x)
        if d[j] < self.r or not inside:
            n = (self.x - C[j]) / (d[j] + 1e-9)
            if not inside:
                n = -n
            self.x = C[j] + n * self.r
            if self.v @ n < 0:
                self.v = self.v - 2 * (self.v @ n) * n
                hit = C[j]
        if len(self.st):
            D = self.x - self.st
            q = np.hypot(*D.T)
            o = q < self.sr + self.r
            if not self.free:
                o[-1] = False
            if o.any():
                k = int(np.argmin(q - self.sr))
                n = D[k] / (q[k] + 1e-9)
                self.x = self.st[k] + n * (self.sr[k] + self.r)
                if self.v @ n < 0:
                    self.v = self.v - 2 * (self.v @ n) * n
                    hit = self.x - n * self.r
            if not self.free and q[-1] > self.sr[-1] + self.r:
                self.free = True
        if hit is not None and self.free:
            self.st = np.vstack([self.st, self.x])
            self.sr = np.append(self.sr, self.r)
            self.sc.append(self.colr(len(self.sr)))
            self.free = False
            self.note(self.x[0], .4 + .5 * min(1, self.r / 50), self.trk.mel.level(1 - self.r / 66))
            self.fx.burst(hit, self.sc[-1], n=8, speed=180, r=3, life=.35, rng=self.rng)
            self.r *= self.k
            a = self.rng.normal(0, .18)
            c, s = math.cos(a), math.sin(a)
            self.v = np.array([c * self.v[0] - s * self.v[1], s * self.v[0] + c * self.v[1]])
            self.v = self.v / np.linalg.norm(self.v) * self.sp
            if self.r < 4.5:
                self.boom(self.x, self.accent, n=60, speed=400, r=5, gain=.7, kind="win", shake=.4)
                self.finish(f"*{len(self.sr):,}* COPIES!", sound=None)

    def inside(self, p):
        A, B = self.walls()
        cr = (B[:, 0] - A[:, 0]) * (p[1] - A[:, 1]) - (B[:, 1] - A[:, 1]) * (p[0] - A[:, 0])
        return bool((cr > 0).all() or (cr < 0).all())

    def timeout(self):
        self.finish(f"*{len(self.sr):,}* COPIES!")

    def draw(self, cv):
        cv.poly(self.poly, (8, 9, 16), fill=True)
        if len(self.sr):
            cv.circles(self.st, self.sr * .96, np.array(self.sc, np.uint8), outline=(10, 10, 20))
        cv.poly(self.poly, _dim(self.accent, .35), 14)
        cv.poly(self.poly, self.accent, 6)
        if self.live:
            cv.circles(self.x[None], np.array([self.r]), np.array([self.colr(0)], np.uint8))
            cv.circle(self.x, self.r, (255, 255, 255), 3)

    def counter(self):
        return f"Copies\n*{len(self.sr):,}*\nSize {int(100 * self.r / 66)}%"

    def thumb_ready(self):
        return self.r < 9

    def thumb_words(self):
        return "1 BALL", f"{len(self.sr):,} COPIES"

    def info(self):
        self.headline = f"Every Bounce Leaves A Copy: {len(self.sr):,} Balls In A {self.sh.title()}"
        return super().info()


# ====================================================================== rotor: arms grow
class Rotor(Story):
    """st|rotor|hero|arms|look"""
    emoji = "🌀"
    family = "machine"
    LOOK = {"sun": (.08, .16), "neon": (.55, .9), "rose": (.9, 1.0), "mint": (.35, .5), "rainbow": (0, 1)}

    @classmethod
    def variants(cls):
        return [(h, n, c) for h in HEROES for n in ("36", "48", "60") for c in cls.LOOK]

    def setup(self):
        r = self.rng
        self.h, self.goal, self.look = self.p[0], int(self.p[1]), self.p[2]
        self.trk.material("metal")
        self.n, self.th, self.w = 3, 0.0, 0.6
        self.Lr = 205.0
        self.hub = 28.0
        h0, h1 = self.LOOK[self.look]
        self.h0, self.h1 = h0, h1
        self.accent = hsv(h0 % 1, .7, 1)
        self.r = 17.0
        self.x = np.array([r.uniform(-200, 200), -300.0])
        self.v = np.array([r.uniform(-200, 200), 0.0])
        self.g = 700.0
        self.cool = 0.0
        self.hook = "Every hit adds an *ARM*\nHow many until it *STOPS* the ball?"
        self.hook = f"Every hit adds an *ARM*\nCan it grow *{self.goal}* arms?"
        self.max_t = 38

    def arms(self):
        return self.th + np.arange(self.n) / self.n * TAU

    def colr(self, k):
        return hsv((self.h0 + (self.h1 - self.h0) * (k / max(1, self.goal - 1))) % 1, .75, 1)

    def update(self, dt):
        self.th += self.w * dt
        self.w *= 1 - .12 * dt
        self.cool -= dt
        self.v[1] += self.g * dt
        self.x = self.x + self.v * dt
        q = np.linalg.norm(self.x)
        if q > 392 - self.r:
            u = self.x / q
            self.x = u * (392 - self.r)
            if self.v @ u > 0:
                self.v = self.v - 2 * (self.v @ u) * u
                sp = max(820.0, float(np.linalg.norm(self.v)))
                d = self.v / (np.linalg.norm(self.v) + 1e-9) * .7 - u * .3      # a little towards the rotor: it never hides at the wall
                self.v = d / np.linalg.norm(d) * sp
                self.trk.tok(self.t, .4, self.pan(self.x[0]))
        if not self.live:
            return
        if q < self.hub + self.r:
            u = self.x / (q + 1e-9)
            self.x = u * (self.hub + self.r)
            if self.v @ u < 0:
                self.v = self.v - 2 * (self.v @ u) * u
        A = self.arms()
        U = np.stack([np.cos(A), np.sin(A)], 1)
        t = np.clip(U @ self.x, 0, self.Lr)
        C = U * t[:, None]
        d = np.hypot(*(self.x - C).T)
        j = int(d.argmin())
        if d[j] < self.r + 4:
            n = (self.x - C[j]) / (d[j] + 1e-9)
            vs = self.w * np.array([-C[j, 1], C[j, 0]])          # speed of the arm at that point
            rel = self.v - vs
            if rel @ n < 0:
                self.v = self.v - 1.9 * (rel @ n) * n
                self.x = C[j] + n * (self.r + 4.5)
                self.w += float(C[j, 0] * (-(rel @ n) * n[1]) - C[j, 1] * (-(rel @ n) * n[0])) / 140000
                self.w = float(np.clip(self.w, -7, 7))
                sp = np.linalg.norm(self.v)
                if sp > 1500:
                    self.v *= 1500 / sp
                if self.cool <= 0:
                    self.cool = .12
                    self.n += 1
                    self.note(self.x[0], .85, self.trk.mel.level(self.n / self.goal))
                    self.fx.burst(C[j], self.colr(self.n), n=10, speed=220, r=3, life=.4, rng=self.rng)
                    self.shake = max(self.shake, .12)
                    if self.n >= self.goal:
                        self.boom((0, 0), self.accent, n=140, speed=650, r=6, gain=.8, kind="win", shake=.7)
                        self.finish(f"*{self.goal}* ARMS!", sound=None)

    def timeout(self):
        self.finish(f"*{self.n}* ARMS!")

    def draw(self, cv):
        cv.circle((0, 0), 396, (8, 8, 15))
        cv.circle((0, 0), 400, _dim(self.accent, .4), 12)
        cv.circle((0, 0), 400, self.accent, 5)
        A = self.arms()
        U = np.stack([np.cos(A), np.sin(A)], 1)
        for k in range(self.n):
            c = self.colr(k)
            cv.line(U[k] * self.hub, U[k] * self.Lr, _dim(c, .35), 15)
            cv.line(U[k] * self.hub, U[k] * self.Lr, c, 7)
            cv.circle(U[k] * self.Lr, 6, (255, 255, 255))
        cv.circle((0, 0), self.hub, (230, 230, 240))
        cv.circle((0, 0), self.hub * .5, self.accent)
        self.put(cv, self.h, self.x, self.r * 1.25, col=(255, 230, 80) if self.h == "ball" else None)

    def counter(self):
        return f"Arms\n*{self.n}*\n{abs(self.w) * 9.55:.0f} rpm"

    def thumb_ready(self):
        return self.n >= self.goal * .8

    def thumb_words(self):
        return "3 ARMS", f"{self.n} ARMS"

    def info(self):
        self.headline = f"Every Hit Adds An Arm: Can {a_(self.h).title()} Build {self.goal}?"
        return super().info()


# ====================================================================== fire vs water
class Fire(Story):
    """st|fire|field|drop"""
    emoji = "🔥"
    family = "spread"
    FIELD = {"grass": ((40, 150, 60), (25, 95, 40)), "forest": ((30, 120, 50), (15, 70, 30)), "wheat": ((220, 180, 70), (160, 120, 40)),
             "flowers": ((210, 90, 160), (120, 50, 100)), "city": ((120, 130, 150), (70, 75, 90))}
    DROP = ["water", "ice", "bubble", "snow"]

    @classmethod
    def variants(cls):
        return [(f, d, s) for f in cls.FIELD for d in cls.DROP for s in ("1", "3", "5")]

    def setup(self):
        r = self.rng
        self.f, self.d, self.starts = self.p[0], self.p[1], int(self.p[2])
        self.trk.material("bubble")
        self.n = 60
        self.cell = 760 / self.n
        self.st = np.zeros((self.n, self.n), np.int8)          # 0 field, 1 fire, 2 ash, 3 saved (wet)
        self.heat = np.zeros((self.n, self.n), np.float32)
        for _ in range(self.starts):
            i, j = r.integers(10, self.n - 10, 2)
            self.st[i - 1:i + 2, j - 1:j + 2] = 1
        self.x = np.array([[r.uniform(-300, 300), -360.0]])
        self.v = np.array([[r.uniform(-250, 250), 0.0]])
        self.rad = 11.0
        self.cap = 40
        self.acc = 0.0
        self.cool = np.zeros(1)
        self.dc = {"water": (60, 150, 255), "ice": (170, 230, 255), "bubble": (120, 210, 255), "snow": (240, 245, 255)}[self.d]
        self.accent = (255, 150, 40)
        self.hook = f"Every {self.d} drop on fire makes *ONE MORE*\nCan they *SAVE* the {self.f}?"
        self.max_t = 36
        self.nx = 0.0
        self.base = self.FIELD[self.f]
        self.noise = r.uniform(.85, 1.1, (self.n, self.n, 1))
        self.spread = {1: .085, 3: .065}.get(self.starts, .05)   # one small fire must still become a real threat

    def ij(self, p):
        return np.clip(((p + 380) / self.cell).astype(int), 0, self.n - 1)

    def tick(self):
        r = self.rng
        F = self.st == 1
        nb = np.zeros_like(F, np.int8)
        nb[1:] += F[:-1]
        nb[:-1] += F[1:]
        nb[:, 1:] += F[:, :-1]
        nb[:, :-1] += F[:, 1:]
        p = 1 - (1 - self.spread) ** nb
        catch = (self.st == 0) & (r.random(F.shape) < p)
        self.heat[F] += 1
        burnt = F & (self.heat > r.uniform(10, 20, F.shape))
        self.st[catch] = 1
        self.st[burnt] = 2

    def update(self, dt):
        r = self.rng
        self.acc += dt
        while self.acc >= 1 / 20:                              # the fire moves 20 steps a second
            self.acc -= 1 / 20
            if self.live:
                self.tick()
        self.v[:, 1] += 650 * dt
        self.x = self.x + self.v * dt
        self.cool -= dt
        for ax in (0, 1):
            lo = self.x[:, ax] < -380 + self.rad
            hi = self.x[:, ax] > 380 - self.rad
            self.x[lo, ax] = -380 + self.rad
            self.x[hi, ax] = 380 - self.rad
            self.v[lo, ax] = np.abs(self.v[lo, ax])
            self.v[hi, ax] = -np.abs(self.v[hi, ax])
            if ax == 1 and hi.any():
                self.v[hi, 1] = -np.maximum(np.abs(self.v[hi, 1]), 780)
                self.v[hi, 0] += r.normal(0, 120, hi.sum())
        if not self.live:
            return
        IJ = self.ij(self.x)
        on = self.st[IJ[:, 1], IJ[:, 0]] == 1
        born = []
        for k in np.nonzero(on & (self.cool <= 0))[0]:
            j, i = IJ[k]
            w = self.st[max(0, i - 2):i + 3, max(0, j - 2):j + 3]
            w[w == 1] = 3
            self.cool[k] = .45
            if len(self.x) + len(born) < self.cap:
                born.append(k)
            if self.t > self.nx:
                self.nx = self.t + .07
                self.sound("sizzle", float(self.x[k, 0]), .35)
                self.note(self.x[k, 0], .6)
        for k in born:
            self.x = np.vstack([self.x, self.x[k]])
            self.v = np.vstack([self.v, self.v[k] * [-1, 1] + r.normal(0, 60, 2)])
            self.cool = np.append(self.cool, .25)
        fire = (self.st == 1).sum()
        if fire == 0 and self.t > 2:
            sv = self.saved()
            self.boom((0, 0), self.dc, n=120, speed=600, r=6, gain=.8, kind="win", shake=.5)
            self.finish(f"*{int(sv * 100)}%* SAVED!" if sv > .35 else f"ONLY *{int(sv * 100)}%* LEFT", sound=None)

    def saved(self):
        return float(((self.st == 0) | (self.st == 3)).mean())

    def timeout(self):
        self.finish(f"*{int(self.saved() * 100)}%* SAVED!")

    def draw(self, cv):
        a, b = np.array(self.base[0], np.float32), np.array(self.base[1], np.float32)
        img = np.empty((self.n, self.n, 3), np.float32)
        img[:] = a
        img *= self.noise
        chk = ((np.add.outer(np.arange(self.n), np.arange(self.n)) % 2) == 0)
        img[chk] = img[chk] * .9 + b * .1
        F = self.st == 1
        fl = np.random.default_rng(int(self.t * 60)).random(F.sum())     # picture only: never touches the physics dice
        img[F] = np.stack([255 + 0 * fl, 90 + 140 * fl, 20 + 40 * fl], 1)
        img[self.st == 2] = (38, 32, 30)
        img[self.st == 3] = img[self.st == 3] * .55 + np.array(self.dc) * .45
        cv.grid(np.clip(img, 0, 255), -380, -380, 760)
        cv.rect(-380, -380, 380, 380, (255, 255, 255), 5)
        cv.circles(self.x, np.full(len(self.x), self.rad), np.tile(np.array(self.dc, np.uint8), (len(self.x), 1)))

    def counter(self):
        return f"Burning\n*{int((self.st == 1).sum()):,}*\nSaved {int(self.saved() * 100)}%"

    def thumb_ready(self):
        return (self.st == 1).mean() > .12 and len(self.x) > 20

    def thumb_words(self):
        return "1 DROP", f"{len(self.x)} DROPS"

    def info(self):
        self.headline = f"Fire vs {self.d.title()}: Can {len(self.x)} Drops Save The {self.f.title()}?"
        return super().info()


GAMES = {"core": Core, "shell": Shell, "paint": Paint, "stamp": Stamp, "rotor": Rotor, "fire": Fire}
for _c in GAMES.values():
    _c.star = True
stories.STORIES.update(GAMES)
stories.GOOD.update({"core": (16, 36), "shell": (15, 36), "paint": (15, 34), "stamp": (14, 38), "rotor": (14, 36), "fire": (14, 35)})

Paint.PAIRS += [("dragon", "snowman"), ("sun", "moon"), ("robot", "virus"), ("bee", "ghost"), ("melon", "orange"), ("heart", "star"),
                ("penguin", "duck"), ("frog", "chick"), ("elephant", "mouse"), ("cake", "icecream"), ("dice", "coin"), ("rocket", "planet"),
                ("eye", "smiley"), ("gift", "tree"), ("car", "house"), ("burger", "pizza"), ("tennis", "football"), ("button", "candy"),
                ("cat", "dragon"), ("snowflake", "sun"), ("mushroom", "flower"), ("egg", "popcorn"), ("crab", "shark"), ("anvil", "balloon")]
Stamp.SHAPE += ["pentagon", "octagon"]
Stamp.PAL.update({"fire": (.97, 1.12), "ice": (.50, .62), "neon": (.75, .95), "gold": (.10, .16), "mint": (.38, .50)})
Fire.FIELD.update({"jungle": ((20, 110, 70), (10, 60, 40)), "meadow": ((120, 190, 70), (70, 120, 40)), "lavender": ((150, 110, 220), (90, 60, 140)),
                   "autumn": ((215, 120, 40), (140, 70, 20))})
