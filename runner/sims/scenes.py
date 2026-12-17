"""The simulations. Each one: a hook line on top, the arena, a live counter at the bottom, a goal that ends it with a
big banner, and a note or sound effect for every hit. Every parameter comes from the seed -> a new video every time.

Add a new sim: subclass Sim, set key, write setup / update / draw / counter, add it to SIMS.
"""
import math
import re
from collections import deque

import numpy as np
from scipy.spatial import cKDTree

from audio import Track
from draw import NEON, hsv, hsv_arr
from engine import ARENA, Box, CircleWall, Fx, PolyWall, Segment, World, collide_boxes

COLOR_NAMES = [("RED", (255, 60, 90)), ("BLUE", (60, 140, 255)), ("YELLOW", (255, 210, 40)),
               ("GREEN", (110, 255, 90)), ("PURPLE", (190, 90, 255)), ("ORANGE", (255, 130, 40)),
               ("PINK", (255, 80, 200)), ("CYAN", (40, 220, 255))]


def plain(markup):
    return re.sub(r"\{#[0-9a-fA-F]{6}\}(.*?)\{\}", r"\1", markup).replace("*", "")


def hx(c):
    return "#%02x%02x%02x" % tuple(int(v) for v in c)


def colored(name, col):
    return "{" + hx(col) + "}" + name + "{}"


class Sim:
    key = "base"
    weight = 1.0
    substeps = 4
    emoji = "🤯"

    def __init__(self, seed):
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.t = 0.0
        self.done_at = None
        self.banner_txt = None
        self.trk = Track(self.rng)
        self.fx = Fx()
        self.accent = hsv(self.rng.random(), 0.7, 1.0)
        self.max_t = float(self.rng.uniform(30, 40))
        self.hold = 2.8
        self.hook = ""
        self.headline = ""
        self.thumb = ""
        self.hue = float(self.rng.random())
        self.setup()

    # -------------------------------------------------- to override
    def setup(self):
        pass

    def update(self, dt):
        pass

    def draw(self, cv):
        pass

    def counter(self):
        return ""

    def timeout(self):
        self.finish(None)

    # -------------------------------------------------- shared
    @property
    def live(self):
        return self.done_at is None

    def frame(self, dt):
        h = dt / self.substeps
        for _ in range(self.substeps):
            self.update(h)
            self.t += h
        self.fx.step(dt)
        if self.done_at is None and self.t >= self.max_t:
            self.timeout()

    def finish(self, banner, sound="win"):
        if self.done_at is None:
            self.done_at = self.t
            self.banner_txt = banner
            if sound:
                self.trk.fx(self.t, sound, 0.9)

    @property
    def finished(self):
        return self.done_at is not None and self.t - self.done_at >= self.hold

    def pan(self, x):
        return float(np.clip(x / ARENA * 0.8, -1, 1))

    def note(self, x=0.0, gain=0.8, midi=None):
        self.trk.note(self.t, midi, gain, self.pan(x))

    def sound(self, kind, x=0.0, gain=0.8):
        self.trk.fx(self.t, kind, gain, self.pan(x))

    def draw_fx(self, cv):
        f = self.fx
        if len(f.life):
            k = np.clip(f.life / f.max, 0, 1)
            cv.circles(f.x, f.r * (0.4 + 0.6 * k), (f.col * k[:, None]).astype(np.uint8))

    def info(self):
        return {"key": self.key, "hook": plain(self.hook), "headline": self.headline, "thumb": self.thumb,
                "emoji": self.emoji, "seconds": round(self.t, 2), "climax": round(self.done_at or self.t, 2)}


# ====================================================================== 1. split on every bounce
class SplitBounce(Sim):
    key = "split"
    weight = 1.4
    emoji = "🤯"

    def setup(self):
        r = self.rng
        self.var = str(r.choice(["x2", "x2", "x3", "fact"]))
        if self.var == "x2":
            self.cap = int(2 ** r.integers(11, 14))
            self.hook = str(r.choice(["Every bounce *DOUBLES* the ball", "1 ball. Every bounce *x2*. How many?",
                                      "Every bounce makes *2* balls"]))
        elif self.var == "x3":
            self.cap = int(3 ** r.integers(7, 9))
            self.hook = str(r.choice(["Every bounce splits it into *3*", "Every bounce *TRIPLES* the ball"]))
        else:
            self.cap = math.factorial(int(r.integers(7, 9)))
            self.hook = "Every bounce multiplies it by the *next number*"
        self.w = World(gravity=(0, r.uniform(650, 950)))
        self.w.walls = [CircleWall(R=ARENA, e=1.0)]
        self.w.min_speed = 430
        self.r0 = r.uniform(18, 24)
        gens = {"x2": math.log2(self.cap), "x3": math.log(self.cap, 3)}.get(self.var, 0)
        if not gens:
            g, gens = 1, 0
            while g < self.cap:
                gens += 1
                g *= gens + 1
        self.gens = max(1.0, gens)
        rf = math.sqrt(0.33 * ARENA ** 2 / self.cap)                   # all balls together fill ~1/3 of the circle
        self.shrink = (rf / self.r0) ** (1 / self.gens)
        self.rmin = max(1.2, rf)
        self.w.b.add([r.uniform(-120, 120), r.uniform(-220, -60)], [r.uniform(-320, 320), 0], self.r0, hsv(self.hue), 0)
        self.cool = r.uniform(17, 21) / self.gens
        self.spread = r.uniform(0.25, 0.55)
        self.headline = f"One Ball Becomes {self.cap:,}"
        self.thumb = f"1 → {self.cap:,}"

    def update(self, dt):
        hits = self.w.step(dt)
        if not self.live:
            return
        b = self.w.b
        for h in hits:
            idx = h.idx[b.cool[h.idx] <= 0]
            room = self.cap - len(b)
            if not len(idx) or room <= 0:
                continue
            gen = b.tag[idx]
            if self.var == "x2":
                m = np.full(len(idx), 2)
            elif self.var == "x3":
                m = np.full(len(idx), 3)
            else:
                m = gen + 2
            cnt = m - 1
            cum = np.cumsum(cnt)
            keep = cum - cnt < room
            idx, gen, cnt = idx[keep], gen[keep], cnt[keep]
            rep = np.repeat(idx, cnt)
            start = np.repeat(np.cumsum(cnt) - cnt, cnt)
            j = np.arange(len(rep)) - start + 1
            rep, j = rep[:room], j[:room]
            ang = np.where(j % 2 == 0, 1, -1) * self.spread * np.ceil(j / 2)
            v = b.v[rep]
            ca, sa = np.cos(ang), np.sin(ang)
            nv = np.stack([v[:, 0] * ca - v[:, 1] * sa, v[:, 0] * sa + v[:, 1] * ca], 1)
            ng = b.tag[rep] + 1
            nr = np.maximum(self.rmin, self.r0 * self.shrink ** ng)
            cols = hsv_arr(self.hue + ng * 0.09 + self.rng.uniform(-0.06, 0.06, len(ng)))
            new = b.add(b.x[rep], nv, nr, cols, ng)
            b.cool[new] = self.cool * self.rng.uniform(0.85, 1.15, len(new))
            b.tag[idx] += 1
            b.r[idx] = np.maximum(self.rmin, self.r0 * self.shrink ** b.tag[idx])
            b.col[idx] = hsv_arr(self.hue + b.tag[idx] * 0.09)
            b.cool[idx] = self.cool * self.rng.uniform(0.85, 1.15, len(idx))
            self.note(float(h.point[:, 0].mean()), 0.75)
        if len(b) >= self.cap:
            self.finish(f"*{self.cap:,}* BALLS!")

    def timeout(self):
        self.finish(f"*{len(self.w.b):,}* BALLS!")

    def info(self):
        d = super().info()
        n = len(self.w.b)
        d["headline"] = f"One Ball Becomes {n:,}"
        d["thumb"] = f"1 → {n:,}"
        return d

    def draw(self, cv):
        cv.circle((0, 0), ARENA, hsv(self.hue, 0.5, 0.95), 5)
        b = self.w.b
        cv.circles(b.x, b.r, b.col)

    def counter(self):
        return f"Balls: *{len(self.w.b):,}*"


# ====================================================================== 2. grow / shrink on every bounce (string art)
class GrowBall(Sim):
    key = "grow"
    weight = 1.1
    emoji = "😮"

    def setup(self):
        r = self.rng
        self.var = str(r.choice(["grow", "grow", "shrink"]))
        self.w = World(gravity=(0, r.uniform(700, 950)))
        self.ring = CircleWall(R=ARENA, e=1.0)
        self.w.walls = [self.ring]
        self.w.min_speed = 400
        self.bounces = 0
        self.anchors, self.acols = [], []
        self.trail = deque(maxlen=18)
        if self.var == "grow":
            self.w.b.add([r.uniform(-100, 100), -150], [r.uniform(-300, 300), 0], 12, (255, 255, 255))
            self.hook = str(r.choice(["Every bounce makes it *BIGGER*", "Every bounce leaves a *string*. Can it fill the circle?"]))
            self.headline = "One Ball Grows Until It Fills The Circle"
            self.gain = r.uniform(0.035, 0.055)
            self.thumb = "FILL IT!"
        else:
            self.w.b.add([0, -100], [r.uniform(-300, 300), 0], r.uniform(55, 75), hsv(self.hue))
            self.hook = "Every bounce *shrinks* the ball and *grows* the wall"
            self.headline = "Every Bounce Shrinks The Ball And Grows The Wall"
            self.thumb = "SHRINK!"

    def update(self, dt):
        hits = self.w.step(dt)
        b = self.w.b
        self.trail.append(b.x[0].copy())
        if not self.live or not hits:
            return
        if b.cool[0] > 0:
            return
        b.cool[0] = 0.06
        self.bounces += 1
        p = hits[0].point[0]
        self.note(float(p[0]))
        if self.var == "grow":
            self.anchors.append(p.copy())
            self.acols.append(hsv(self.hue + self.bounces * 0.031))
            b.r[0] += b.r[0] * self.gain + 1.0
            if b.r[0] >= ARENA * 0.82:
                self.finish("It filled the *CIRCLE*!")
        else:
            self.ring.R -= 7.5
            b.r[0] *= 0.94
            d = np.linalg.norm(b.x[0])
            if d > self.ring.R - b.r[0]:
                b.x[0] *= (self.ring.R - b.r[0] - 1) / d
            if self.ring.R < 70 or b.r[0] < 4:
                self.finish(f"*{self.bounces}* bounces!")

    def draw(self, cv):
        b = self.w.b
        c = b.x[0]
        if self.var == "grow":
            cv.circle((0, 0), ARENA, (230, 230, 240), 4)
            if self.anchors:
                A = np.array(self.anchors[-450:])
                cv.lines(A, np.repeat(c[None], len(A), 0), self.acols[-450:], 1.4)
            cv.circle(c, b.r[0], (12, 12, 18))
            cv.circle(c, b.r[0], hsv(self.hue + self.bounces * 0.031), 4)
        else:
            th = ARENA + 8 - self.ring.R
            cv.circle((0, 0), self.ring.R + th / 2, hsv(self.hue + 0.5, 0.75, 0.75), th)
            cv.circle((0, 0), self.ring.R, (255, 255, 255), 3)
            cv.trail(list(self.trail), hsv(self.hue), b.r[0] * 0.8)
            cv.circle(c, b.r[0], hsv(self.hue))

    def counter(self):
        if self.var == "grow":
            return f"Bounces: *{self.bounces}*   Size: *{int(self.w.b.r[0] / (ARENA * 0.82) * 100)}%*"
        return f"Bounces: *{self.bounces}*"


# ====================================================================== 3. polygon gains a side
class PolyGrow(Sim):
    key = "poly"
    weight = 1.0
    emoji = "🔺"

    def setup(self):
        r = self.rng
        self.goal = int(r.choice([24, 30, 36, 40, 50]))
        self.poly = PolyWall(R=ARENA * 0.97, sides=3, omega=float(r.choice([-1, 1]) * r.uniform(0.35, 0.7)), e=1.0)
        self.w = World(gravity=(0, r.uniform(750, 950)))
        self.w.walls = [self.poly]
        self.w.min_speed = 470
        self.w.b.add([0, 0], [r.uniform(-300, 300), -200], 28, (255, 255, 255))
        self.trail = deque(maxlen=22)
        self.hook = str(r.choice(["Every bounce adds a *SIDE*", "Can a *triangle* become a *circle*?",
                                  f"Every bounce adds a corner. Can it reach *{self.goal}*?"]))
        self.headline = "Can A Triangle Become A Circle?"
        self.thumb = "3 → ●"

    def update(self, dt):
        hits = self.w.step(dt)
        b = self.w.b
        d = np.linalg.norm(b.x[0])
        lim = self.poly.R * math.cos(math.pi / self.poly.sides) - b.r[0]
        if d > self.poly.R:                                   # safety: never lose the ball through a corner
            b.x[0] *= lim / d
        self.trail.append(b.x[0].copy())
        sp = float(np.linalg.norm(b.v[0]))
        if sp > 1500:
            b.v[0] *= 1500 / sp
        if not self.live or not hits or b.cool[0] > 0:
            return
        b.cool[0] = 0.1
        self.poly.sides += 1
        self.note(float(hits[0].point[0, 0]))
        if self.poly.sides >= self.goal:
            self.finish("It became a *CIRCLE*!")

    def draw(self, cv):
        col = hsv(self.hue + self.poly.sides * 0.025)
        cv.poly(self.poly.verts(), col, 6)
        cv.trail(list(self.trail), col, 10)
        p = self.w.b.x[0]
        cv.circle(p, 28, (255, 255, 255))
        cv.label(str(self.poly.sides), p, 30, (10, 10, 10))

    def counter(self):
        return f"Sides: *{self.poly.sides}*"


# ====================================================================== 4. escape the rings
class EscapeRings(Sim):
    key = "rings"
    weight = 1.4
    emoji = "😱"

    def setup(self):
        r = self.rng
        n = int(r.integers(7, 13))
        self.n = n
        self.rb = 8.0
        radii = np.linspace(60, ARENA, n)
        self.rings = []
        for i, R in enumerate(radii):
            hw = max(0.42, 1.8 * self.rb / R) + r.uniform(0.0, 0.15)
            om = (1 if i % 2 else -1) * r.uniform(1.0, 2.2)
            self.rings.append(CircleWall(R=R, gaps=[(r.uniform(0, 2 * math.pi), hw)], omega=om, e=1.0))
        self.w = World(gravity=(0, r.uniform(250, 450)))
        self.w.walls = list(self.rings)
        self.w.min_speed = 420
        a = r.uniform(0, 2 * math.pi)
        self.w.b.add([0, 0], [math.cos(a) * 380, math.sin(a) * 380], self.rb, (255, 255, 255))
        self.cur = 0
        self.trail = deque(maxlen=24)
        self.hook = str(r.choice([f"Can the ball escape *{n}* rings?", f"*{n}* spinning rings. *1* ball. Can it get out?"]))
        self.headline = f"Can A Ball Escape {n} Spinning Rings?"
        self.thumb = f"{n} RINGS"

    def update(self, dt):
        hits = self.w.step(dt)
        b = self.w.b
        if not len(b):
            return
        self.trail.append(b.x[0].copy())
        if hits and b.cool[0] <= 0:
            b.cool[0] = 0.05
            self.note(float(b.x[0, 0]), 0.7)
        if self.cur < self.n:
            ring = self.rings[self.cur]
            if np.linalg.norm(b.x[0]) > ring.R + self.rb * 0.6:
                ring.alive = False
                a = np.linspace(0, 2 * math.pi, 70, endpoint=False)
                pts = np.stack([np.cos(a), np.sin(a)], 1) * ring.R
                self.fx.burst(pts, hsv(self.hue + self.cur / self.n * 0.8), speed=260, r=3.5, life=1.0, rng=self.rng)
                self.sound("shatter", float(b.x[0, 0]), 0.75)
                b.v[0] *= 1.04
                self.cur += 1
                if self.cur == self.n and self.live:
                    self.finish(f"*ESCAPED* all {self.n} rings!")
        if np.abs(b.x[0]).max() > ARENA * 1.6:
            b.keep(np.zeros(1, bool))

    def timeout(self):
        k = self.n - self.cur
        self.finish(f"*{k}* ring{'s' if k != 1 else ''} left...")

    def draw(self, cv):
        for i, ring in enumerate(self.rings):
            if not ring.alive:
                continue
            g, hw = ring.gaps[0]
            a0 = g + ring.angle + hw
            cv.arc((0, 0), ring.R, a0, a0 + 2 * math.pi - 2 * hw, hsv(self.hue + i / self.n * 0.8), 5)
        if len(self.w.b):
            cv.trail(list(self.trail), hsv(self.hue + 0.5, 0.5), 7)
            cv.circle(self.w.b.x[0], self.rb, (255, 255, 255))

    def counter(self):
        return f"Rings left: *{self.n - self.cur}*"


# ====================================================================== 5. hydraulic press
class Press(Sim):
    key = "press"
    weight = 1.2
    emoji = "💀"
    substeps = 4

    def setup(self):
        r = self.rng
        self.X, self.floor, self.top = 300.0, 360.0, -395.0
        self.w = World(gravity=(0, 900), collide=True, e_ball=0.15, iters=3, drag=0.8)
        self.w.walls = [Segment((-self.X - 7, -400), (-self.X - 7, self.floor + 7), 14, e=0.2),
                        Segment((self.X + 7, -400), (self.X + 7, self.floor + 7), 14, e=0.2),
                        Segment((-self.X - 7, self.floor + 7), (self.X + 7, self.floor + 7), 14, e=0.2)]
        rad = r.uniform(22, 30)
        per_row = int((2 * self.X) // (2 * rad))
        rows = int(r.integers(3, 6))
        self.n0 = per_row * rows
        xs = (np.arange(per_row) - (per_row - 1) / 2) * 2 * rad
        pts, cols = [], []
        for k in range(rows):
            for i, x in enumerate(xs):
                pts.append([x + r.uniform(-2, 2), self.floor - rad - k * 2 * rad * 0.98 - 1])
                cols.append(hsv(self.hue + (i + k * 3) * 0.045))
        self.w.b.add(np.array(pts), [0, 0], rad, np.array(cols, np.uint8), 0)
        self.rmin = 4.6
        self.plate_y = self.top                 # bottom edge of the plate
        self.th = 28.0
        self.plate = Segment((-self.X + 14, self.plate_y - self.th / 2), (self.X - 14, self.plate_y - self.th / 2), self.th, e=0.05)
        self.w.walls.append(self.plate)
        self.stops = [self.floor - 2 * rad * rows * 0.55, self.floor - 70, self.floor - 26]
        self.max_t = float(r.uniform(38, 46))
        self.cycle, self.phase, self.wait = 0, "wait", 1.2
        self.hook = str(r.choice(["Every crushed ball splits into *3*", "How many pieces can the *press* make?",
                                  f"A hydraulic press vs *{self.n0}* balls"]))
        self.headline = f"A Hydraulic Press vs {self.n0} Balls"
        self.thumb = "CRUSHED"

    def update(self, dt):
        b = self.w.b
        speed = 0.0
        if self.phase == "wait":
            self.wait -= dt
            if self.wait <= 0:
                self.phase = "down"
        elif self.phase == "down":
            near = len(b) and ((b.x[:, 1] - b.r) < self.plate_y + 30).any()
            speed = 55.0 if near else 260.0
            if self.plate_y >= self.stops[self.cycle]:
                self.phase, self.wait = "hold", 0.5
        elif self.phase == "hold":
            self.wait -= dt
            if self.wait <= 0:
                self.phase = "up"
        elif self.phase == "up":
            speed = -420.0
            if self.plate_y <= self.top + 40:
                self.cycle += 1
                if self.cycle >= len(self.stops) or self.t > self.max_t - 8:
                    self.phase = "end"
                    if self.live:
                        self.finish(f"*{self.n0}* balls → *{len(b):,}* pieces!")
                else:
                    self.phase, self.wait = "wait", 0.3
        self.plate.vel[:] = (0, speed)
        self.w.step(dt)                          # moves the plate by its velocity
        self.plate_y = float(self.plate.a[1]) + self.th / 2
        if len(b):
            lost = (np.abs(b.x[:, 0]) > self.X + 5) | (b.x[:, 1] > self.floor + 20) | (b.x[:, 1] < -430)
            if lost.any():
                b.keep(~lost)
        if self.phase == "down" and self.live:
            self.crush()

    def crush(self):
        b = self.w.b
        if not len(b):
            return
        touch = ((b.x[:, 1] - b.r) < self.plate_y + 1.5) & (b.x[:, 1] > self.plate_y) & (b.r * 0.58 >= self.rmin)
        if not touch.any():
            return
        ov = np.zeros(len(b))
        pr = self.w.pairs
        if len(pr):
            i, j = pr[:, 0], pr[:, 1]
            ok = (i < len(b)) & (j < len(b))
            i, j = i[ok], j[ok]
            d = np.hypot(*(b.x[j] - b.x[i]).T)
            o = (b.r[i] + b.r[j] - d) / np.minimum(b.r[i], b.r[j])
            np.maximum.at(ov, i, o)
            np.maximum.at(ov, j, o)
        squeezed = touch & ((ov > 0.22) | (b.x[:, 1] + b.r > self.floor - 2))
        idx = np.nonzero(squeezed)[0][:6]
        if not len(idx):
            return
        newx, newv, newr, newc, newt = [], [], [], [], []
        for k in idx:
            r2 = b.r[k] * 0.58
            a0 = self.rng.uniform(0, 2 * math.pi)
            base = np.array(hsv(self.hue + (b.tag[k] + 1) * 0.09 + self.rng.uniform(-0.03, 0.03)), np.uint8)
            for m in range(3):
                a = a0 + m * 2 * math.pi / 3
                newx.append(b.x[k] + b.r[k] * 0.42 * np.array([math.cos(a), math.sin(a)]))
                newv.append([math.cos(a) * 120, -40])
                newr.append(r2)
                newc.append(base)
                newt.append(b.tag[k] + 1)
            self.fx.burst(b.x[k], b.col[k], n=8, speed=220, r=2.5, life=0.5, rng=self.rng, spread=b.r[k] * 0.5)
            self.sound("crush", float(b.x[k, 0]), 0.6)
        keep = np.ones(len(b), bool)
        keep[idx] = False
        b.keep(keep)
        self.w.pairs = np.zeros((0, 2), int)
        b.add(np.array(newx), np.array(newv, float), np.array(newr), np.array(newc, np.uint8), np.array(newt))

    def draw(self, cv):
        X, F = self.X, self.floor
        wall = (150, 160, 180)
        cv.line((-X - 7, -400), (-X - 7, F + 7), wall, 14)
        cv.line((X + 7, -400), (X + 7, F + 7), wall, 14)
        cv.line((-X - 7, F + 7), (X + 7, F + 7), wall, 14)
        b = self.w.b
        cv.circles(b.x, b.r, b.col)
        y0, y1 = self.plate_y - self.th, self.plate_y
        cv.rect(-95, -900, -70, y0, (55, 58, 70))
        cv.rect(70, -900, 95, y0, (55, 58, 70))
        cv.rect(-X + 14, y0, X - 14, y1, (225, 190, 30))
        step = 36
        for x in np.arange(-X + 14, X - 14, step):
            x2 = min(x + step / 2, X - 14)
            cv.poly([(x, y1), (x + 10, y0), (x2 + 10, y0), (x2, y1)], (20, 20, 20), fill=True)
        cv.rect(-X + 14, y0, X - 14, y1, (255, 230, 120), 2)

    def counter(self):
        return f"Pieces: *{len(self.w.b):,}*"

    def timeout(self):
        self.finish(f"*{self.n0}* balls → *{len(self.w.b):,}* pieces!")

    def info(self):
        d = super().info()
        d["headline"] = f"A Hydraulic Press Crushes {self.n0} Balls Into {len(self.w.b):,} Pieces"
        d["thumb"] = f"{len(self.w.b):,} PIECES"
        return d


# ====================================================================== 6. rainbow sand fills a container
class SandFill(Sim):
    key = "sand"
    weight = 1.0
    emoji = "🌈"
    substeps = 3

    def setup(self):
        r = self.rng
        self.shape = str(r.choice(["hourglass", "jar", "funnel"]))
        self.rg = float(r.uniform(3.6, 4.8))
        self.w = World(gravity=(0, 900), collide=True, e_ball=0.05, iters=2, drag=1.2)
        S = lambda a, b: Segment(a, b, 10, e=0.05)                               # noqa: E731
        if self.shape == "hourglass":
            W, n = 260, 26
            self.segs = [((-W, -330), (-n, -22)), ((-n, -22), (-n, 22)), ((-n, 22), (-W, 330)),
                         ((W, -330), (n, -22)), ((n, -22), (n, 22)), ((n, 22), (W, 330)), ((-W, 330), (W, 330))]
            self.hook = "How many grains fit in the *hourglass*?"
        elif self.shape == "jar":
            self.segs = [((-210, -190), (-210, 320)), ((-210, 320), (210, 320)), ((210, 320), (210, -190)),
                         ((-210, -190), (-110, -280)), ((210, -190), (110, -280))]
            self.hook = "Filling a jar with *rainbow sand*"
        else:
            self.segs = [((-330, -320), (-30, -90)), ((330, -320), (30, -90)), ((-280, -40), (-280, 350)),
                         ((-280, 350), (280, 350)), ((280, 350), (280, -40))]
            self.hook = "Pouring *rainbow sand* through a funnel"
        self.w.walls = [S(a, b) for a, b in self.segs]
        self.cap = int(min(9000, r.integers(4500, 9000)))
        self.spawned = 0
        self.acc = 0.0
        self.band = float(r.uniform(500, 1100))
        self.headline = "Rainbow Sand"
        self.thumb = "RAINBOW SAND"

    def update(self, dt):
        b = self.w.b
        if self.live:
            rate = 30 + min(1.0, self.t / 15) * 130
            self.acc += rate * dt
            k = int(self.acc)
            if k:
                self.acc -= k
                xs = self.rng.uniform(-22, 22, k)
                ys = -385 - self.rng.uniform(0, 12, k)
                cols = np.array([hsv(self.hue + (self.spawned + i) / self.band) for i in range(k)], np.uint8)
                b.add(np.stack([xs, ys], 1), np.stack([self.rng.normal(0, 20, k), np.full(k, 160.0)], 1), self.rg, cols)
                if (self.spawned + k) // 60 != self.spawned // 60:
                    self.note(0, 0.45, self.trk.mel.level(self.spawned / self.cap))
                self.spawned += k
            if self.spawned >= self.cap or (len(b) > 50 and (b.x[:, 1] < -300).sum() > 120):
                self.final = len(b)
                self.finish(f"*{len(b):,}* grains!")
        self.w.step(dt)
        if len(b):
            out = np.abs(b.x).max(1) > 700
            if out.any():
                b.keep(~out)

    def draw(self, cv):
        for a, c in self.segs:
            cv.line(a, c, (170, 220, 255), 6)
        b = self.w.b
        cv.circles(b.x, b.r, b.col)

    def counter(self):
        return f"Grains: *{len(self.w.b):,}*"

    def info(self):
        d = super().info()
        n = getattr(self, "final", len(self.w.b))
        d["headline"] = f"{n:,} Grains Of Rainbow Sand"
        d["thumb"] = f"{n:,} GRAINS"
        return d


# ====================================================================== 7. galton board
class Galton(Sim):
    key = "galton"
    weight = 0.9
    emoji = "📊"

    def setup(self):
        r = self.rng
        self.rows = int(r.integers(11, 15))
        sp, self.pr, self.rb = 27.0, 3.5, 4.2
        self.sp = sp
        pegs, prow = [], []
        for i in range(self.rows):
            y = -300 + i * sp * 0.87
            for k in range(i + 3):
                pegs.append(((k - (i + 2) / 2) * sp, y))
                prow.append(i)
        self.pegs = np.array(pegs)
        self.prow = np.array(prow)
        self.tree = cKDTree(self.pegs)
        ylast = self.pegs[:, 1].max()
        nb = self.rows + 4
        self.edges = (np.arange(nb + 1) - nb / 2) * sp
        self.top_div = ylast + sp * 0.9
        self.floor = 385.0
        W = self.edges[-1]
        segs = [Segment((x, self.top_div), (x, self.floor), 3, e=0.1) for x in self.edges]
        segs.append(Segment((-W, self.floor + 3), (W, self.floor + 3), 6, e=0.1))
        apex = (self.pegs[0][1] - sp)
        y0, y1 = self.pegs[0][1], ylast
        x0, x1 = sp + sp * 0.5, (self.rows + 1) / 2 * sp + sp * 0.5          # just outside the outer pegs
        k = (x1 - x0) / (y1 - y0)
        top = y0 - 25
        xt = max(20.0, x0 - k * 25)
        for sg in (-1, 1):                                    # entry chute + guides along the outer pegs
            segs.append(Segment((sg * xt, -405), (sg * xt, top), 4, e=0.3))
            segs.append(Segment((sg * xt, top), (sg * x1, y1), 4, e=0.3))
        segs.append(Segment((-x1, y1), (-W, self.top_div), 4, e=0.3))
        segs.append(Segment((x1, y1), (W, self.top_div), 4, e=0.3))
        self.segs = segs
        self.w = World(gravity=(0, 900), collide=True, e_ball=0.2, iters=2, drag=0.4)
        self.w.walls = segs
        self.total = int(r.choice([500, 600, 700, 800]))
        self.spawned, self.acc, self.last = 0, 0.0, 0.0
        self.rate = self.total / r.uniform(20, 26)
        self.pal = [NEON[int(i)] for i in r.choice(len(NEON), 3, replace=False)]
        self.hook = str(r.choice([f"*{self.total}* balls. *1* perfect curve?", "Every ball picks *left* or *right*",
                                  "Will they make a *bell curve*?"]))
        self.headline = f"{self.total:,} Balls Make A Perfect Bell Curve"
        self.thumb = "BELL CURVE"

    def update(self, dt):
        b = self.w.b
        if self.spawned < self.total:
            self.acc += self.rate * dt
            while self.acc >= 1 and self.spawned < self.total:
                self.acc -= 1
                b.add([self.rng.normal(0, 1.5), -390], [self.rng.normal(0, 6), 60], self.rb,
                      self.pal[self.spawned % len(self.pal)])
                self.spawned += 1
                self.last = self.t
        self.w.step(dt)
        if not len(b):
            return
        d, k = self.tree.query(b.x, distance_upper_bound=self.rb + self.pr)
        hit = np.nonzero(np.isfinite(d))[0]
        if len(hit):
            p = self.pegs[k[hit]]
            n = (b.x[hit] - p) / (d[hit, None] + 1e-9)
            b.x[hit] = p + n * (self.rb + self.pr)
            vn = np.einsum("ij,ij->i", b.v[hit], n)
            into = vn < 0
            b.v[hit[into]] -= (1.15 * vn[into])[:, None] * n[into]
            b.v[hit[into], 0] += self.rng.normal(0, 4, into.sum())
            fast = hit[into][np.abs(vn[into]) > 50]
            if len(fast) and self.rng.random() < 0.6:
                row = self.prow[k[fast[0]]]
                self.note(float(b.x[fast[0], 0]), 0.5, self.trk.mel.level(1 - row / self.rows))
        if self.live and self.spawned >= self.total and self.t - self.last > 3.0:
            self.finish("A perfect *BELL CURVE*!")

    def draw(self, cv):
        for s in self.segs:
            cv.line(s.a, s.b, (150, 170, 200), s.thick)
        cv.circles(self.pegs, np.full(len(self.pegs), self.pr), np.full((len(self.pegs), 3), 235, np.uint8))
        b = self.w.b
        cv.circles(b.x, b.r, b.col)
        if not self.live and len(b) > 20:
            inb = b.x[:, 1] > self.top_div
            xb = b.x[inb, 0]
            mu, sd = float(xb.mean()), float(xb.std()) + 1e-6
            centre = np.abs(xb - mu) < self.sp / 2
            top = float(b.x[inb][centre, 1].min() - self.rb) if centre.any() else self.floor - 40
            xs = np.linspace(self.edges[0], self.edges[-1], 120)
            ys = self.floor - (self.floor - top) * np.exp(-0.5 * ((xs - mu) / sd) ** 2)
            k = min(1.0, (self.t - self.done_at) / 0.8)
            m = max(2, int(len(xs) * k))
            cv.poly(np.stack([xs[:m], ys[:m]], 1), self.accent, 4, closed=False)

    def counter(self):
        return f"Balls: *{self.spawned:,}*/{self.total:,}"


# ====================================================================== 8. colour war (paint the arena)
class ColorWar(Sim):
    key = "war"
    weight = 1.1
    emoji = "⚔️"
    substeps = 4

    def setup(self):
        r = self.rng
        self.nt = int(r.choice([2, 2, 3, 4]))
        pick = r.choice(len(COLOR_NAMES), self.nt, replace=False)
        self.teams = [COLOR_NAMES[int(i)] for i in pick]
        self.n = int(r.choice([20, 24, 28, 32]))
        self.size = 760.0
        self.x0 = -self.size / 2
        self.cell = self.size / self.n
        g = np.zeros((self.n, self.n), np.int32)
        yy, xx = np.mgrid[0:self.n, 0:self.n]
        if self.nt == 2:
            g[:, self.n // 2:] = 1
        elif self.nt == 3:
            ang = np.arctan2(yy - self.n / 2 + 0.5, xx - self.n / 2 + 0.5)
            g = ((ang + math.pi) / (2 * math.pi) * 3).astype(np.int32) % 3
        else:
            g = (xx >= self.n // 2).astype(np.int32) + 2 * (yy >= self.n // 2)
        self.g = g
        self.dark = np.array([[int(c * 0.42) for c in col] for _, col in self.teams], np.uint8)
        self.balls = []
        per = int(r.choice([1, 1, 2]))
        self.speed = r.uniform(520, 680)
        for t in range(self.nt):
            cells = np.argwhere(g == t)
            for _ in range(per):
                cy, cx = cells[r.integers(len(cells))]
                a = r.uniform(0, 2 * math.pi)
                self.balls.append([self.x0 + (cx + 0.5) * self.cell, self.x0 + (cy + 0.5) * self.cell,
                                   math.cos(a) * self.speed, math.sin(a) * self.speed, t])
        self.rb = self.cell * 0.42
        names = [colored(nm, col) for nm, col in self.teams]
        self.hook = (f"{names[0]} vs {names[1]}: who paints the arena?" if self.nt == 2 else
                     f"*{self.nt}* colors. *1* arena. Every hit steals a square")
        self.headline = (f"{self.teams[0][0].title()} vs {self.teams[1][0].title()}: Who Paints The Arena?"
                         if self.nt == 2 else f"{self.nt} Colors Fight For The Arena")
        self.thumb = "WHO WINS?"
        self.max_t = float(r.uniform(32, 42))

    def update(self, dt):
        n, cell, x0 = self.n, self.cell, self.x0
        flips = 0
        for bl in self.balls:
            bl[0] += bl[2] * dt
            bl[1] += bl[3] * dt
            lo, hi = x0 + self.rb, -x0 - self.rb
            if bl[0] < lo or bl[0] > hi:
                bl[0] = min(max(bl[0], lo), hi)
                bl[2] = -bl[2]
            if bl[1] < lo or bl[1] > hi:
                bl[1] = min(max(bl[1], lo), hi)
                bl[3] = -bl[3]
            if not self.live:
                continue
            for dx, dy, axis in ((self.rb, 0, 2), (-self.rb, 0, 2), (0, self.rb, 3), (0, -self.rb, 3)):
                cx = int((bl[0] + dx - x0) // cell)
                cy = int((bl[1] + dy - x0) // cell)
                if 0 <= cx < n and 0 <= cy < n and self.g[cy, cx] != bl[4]:
                    self.g[cy, cx] = bl[4]
                    if (axis == 2 and bl[2] * dx > 0) or (axis == 3 and bl[3] * dy > 0):
                        bl[axis] = -bl[axis]
                    flips += 1
                    a = self.rng.uniform(-0.05, 0.05)
                    vx, vy = bl[2], bl[3]
                    bl[2], bl[3] = vx * math.cos(a) - vy * math.sin(a), vx * math.sin(a) + vy * math.cos(a)
                    if self.rng.random() < 0.5:
                        self.note(bl[0], 0.55)
                    break

    def shares(self):
        c = np.bincount(self.g.ravel(), minlength=self.nt)
        return c / c.sum()

    def timeout(self):
        s = self.shares()
        w = int(np.argmax(s))
        nm, col = self.teams[w]
        self.finish(f"{colored(nm, col)} *WINS* ({int(round(s[w] * 100))}%)!")

    def draw(self, cv):
        cv.grid(self.dark[self.g], self.x0, self.x0, self.size)
        cv.rect(self.x0, self.x0, -self.x0, -self.x0, (230, 230, 240), 3)
        for bl in self.balls:
            nm, col = self.teams[bl[4]]
            cv.circle((bl[0], bl[1]), self.rb, col)
            cv.circle((bl[0], bl[1]), self.rb, (255, 255, 255), 2)

    def counter(self):
        s = self.shares()
        return "   ".join(f"{colored(nm, col)} {int(round(s[i] * 100))}%" for i, (nm, col) in enumerate(self.teams))


# ====================================================================== 9. the eater
class Eater(Sim):
    key = "eater"
    weight = 1.1
    emoji = "😋"

    def setup(self):
        r = self.rng
        self.N = int(r.choice([400, 600, 800, 1000, 1200]))
        self.rf = 4.5
        a = r.uniform(0, 2 * math.pi, self.N * 2)
        d = np.sqrt(r.uniform(0.04, 1, self.N * 2)) * (ARENA - 14)
        pts = np.stack([np.cos(a) * d, np.sin(a) * d], 1)
        pts = pts[np.linalg.norm(pts - [0, -200], axis=1) > 60][:self.N]
        self.N = len(pts)
        self.food = pts
        self.fcol = np.array([NEON[int(i)] for i in r.integers(0, len(NEON), self.N)], np.uint8)
        self.w = World(gravity=(0, r.uniform(650, 850)))
        self.w.walls = [CircleWall(R=ARENA, e=1.0)]
        self.w.min_speed = 430
        self.w.b.add([0, -200], [r.uniform(-350, 350), 0], 14, (255, 255, 255))
        self.g = (0.45 * ARENA) ** 2 / (self.N * self.rf ** 2)
        self.eaten = 0
        self.hook = str(r.choice([f"Can it eat all *{self.N:,}* balls?", "Every ball it eats makes it *BIGGER*"]))
        self.headline = f"One Ball Eats {self.N:,} Balls"
        self.thumb = f"ATE {self.N:,}"

    def update(self, dt):
        self.w.step(dt)
        b = self.w.b
        if not len(self.food) or not self.live:
            return
        if self.t > self.max_t * 0.45:                        # leftovers drift to the middle
            self.food *= 1 - 0.05 * dt
        R = b.r[0]
        d2 = ((self.food - b.x[0]) ** 2).sum(1)
        m = d2 < (R + self.rf) ** 2
        k = int(m.sum())
        if k:
            self.food, self.fcol = self.food[~m], self.fcol[~m]
            self.eaten += k
            b.r[0] = math.sqrt(R * R + self.g * k * self.rf ** 2)
            self.note(float(b.x[0, 0]), 0.55, self.trk.mel.level(self.eaten / self.N))
            if not len(self.food):
                self.finish(f"It ate *ALL {self.N:,}*!")

    def timeout(self):
        self.finish(f"*{len(self.food):,}* survived!")

    def draw(self, cv):
        cv.circle((0, 0), ARENA, hsv(self.hue, 0.4, 0.9), 4)
        cv.circles(self.food, np.full(len(self.food), self.rf), self.fcol)
        b = self.w.b
        p, R = b.x[0], b.r[0]
        cv.circle(p, R, hsv(self.hue, 0.65, 1.0))
        v = b.v[0] / (np.linalg.norm(b.v[0]) + 1e-6)
        side = np.array([-v[1], v[0]])
        for s in (-1, 1):
            e = p + v * R * 0.3 + side * s * R * 0.36
            cv.circle(e, R * 0.22, (255, 255, 255))
            cv.circle(e + v * R * 0.09, R * 0.11, (10, 10, 10))

    def counter(self):
        return f"Left: *{len(self.food):,}*"


# ====================================================================== 10. spinning blades gauntlet
class Gauntlet(Sim):
    key = "blades"
    weight = 1.0
    emoji = "😬"

    def setup(self):
        r = self.rng
        self.N = int(r.integers(18, 36))
        self.ring = CircleWall(R=ARENA, gaps=[(math.pi / 2, 0.17)], e=0.8)
        blades = []
        cand = [(x, y) for y in np.linspace(-170, 250, 5) for x in np.linspace(-280, 280, 5)]
        r.shuffle(cand)
        M = int(r.integers(13, 19))
        for n_b, (x, y) in enumerate(cand[:M]):
            x += r.uniform(-25, 25)
            if math.hypot(x, y) > ARENA - 110:
                continue
            L = r.uniform(90, 160)
            a = r.uniform(0, math.pi)
            d = np.array([math.cos(a), math.sin(a)]) * L / 2
            deadly = n_b % 2 == 0
            blades.append(Segment(np.array([x, y]) - d, np.array([x, y]) + d, 9, e=0.7,
                                  omega=float(r.choice([-1, 1]) * r.uniform(1.2, 2.6)), pivot=(x, y),
                                  kind="blade" if deadly else "wall"))
        self.blades = blades
        self.M = sum(1 for s in blades if s.kind == "blade")
        self.w = World(gravity=(0, 650), collide=True, e_ball=0.6, iters=1)
        self.w.walls = [self.ring] + blades
        self.waiting = self.N
        self.next_drop = 0.0
        self.out = 0
        self.dead = 0
        self.hook = str(r.choice([f"*{self.N}* balls vs *{self.M}* spinning blades. Who gets out?",
                                  "Touch a " + colored("red", (255, 50, 70)) + " blade and you *pop*"]))
        self.headline = f"{self.N} Balls vs {self.M} Spinning Blades"
        self.thumb = f"{self.N} vs {self.M}"

    def update(self, dt):
        b = self.w.b
        if self.waiting and self.t >= self.next_drop:      # balls drop in small waves
            k = min(self.waiting, int(self.rng.integers(2, 5)))
            xs = self.rng.uniform(-200, 200, k)
            cols = np.array([NEON[(self.N - self.waiting + i) % len(NEON)] for i in range(k)], np.uint8)
            b.add(np.stack([xs, np.full(k, -340.0)], 1), np.stack([self.rng.uniform(-60, 60, k), np.zeros(k)], 1), 11, cols)
            self.waiting -= k
            self.next_drop = self.t + self.rng.uniform(0.6, 1.2)
        hits = self.w.step(dt)
        if not len(b):
            return
        kill = np.zeros(len(b), bool)
        for h in hits:
            if getattr(h.wall, "kind", "") == "blade":
                kill[h.idx] = True
            elif h.wall is not self.ring and self.rng.random() < 0.3:
                self.note(float(h.point[0, 0]), 0.5)
        for i in np.nonzero(kill)[0]:
            self.fx.burst(b.x[i], b.col[i], n=26, speed=330, r=3.2, life=0.8, rng=self.rng)
            self.sound("pop", float(b.x[i, 0]), 0.8)
        esc = b.x[:, 1] > ARENA + 15
        for i in np.nonzero(esc)[0]:
            self.note(float(b.x[i, 0]), 0.9, self.trk.mel.level(0.9))
        self.dead += int(kill.sum())
        self.out += int((esc & ~kill).sum())
        if kill.any() or esc.any():
            b.keep(~(kill | esc))
        if self.live and not len(b) and not self.waiting:
            self.finish(f"*{self.out}* made it out!")

    def timeout(self):
        self.finish(f"*{self.out}* made it out!")

    def draw(self, cv):
        g, hw = self.ring.gaps[0]
        cv.arc((0, 0), ARENA, g + hw, g + 2 * math.pi - hw, (220, 225, 240), 5)
        for s in self.blades:
            col = (255, 50, 70) if s.kind == "blade" else (230, 230, 240)
            cv.line(s.a, s.b, col, s.thick)
            cv.circle(s.pivot, 5, (40, 40, 50))
        b = self.w.b
        cv.circles(b.x, b.r, b.col)

    def counter(self):
        return f"Alive: *{len(self.w.b) + self.waiting}*   Out: *{self.out}*   Popped: *{self.dead}*"


# ====================================================================== 11. brick breaker
class Bricks(Sim):
    key = "bricks"
    weight = 1.0
    emoji = "🧱"

    def setup(self):
        r = self.rng
        rows, cols = int(r.integers(6, 10)), int(r.integers(9, 13))
        L = 380.0
        cw = (2 * L - 20) / cols
        ch = 30.0
        self.maxhp = int(r.integers(2, 5))
        self.bricks = []
        for i in range(rows):
            for j in range(cols):
                x0 = -L + 10 + j * cw
                y0 = -L + 20 + i * (ch + 4)
                hp = int(r.integers(1, self.maxhp + 1))
                self.bricks.append(Box(x0 + 2, y0, x0 + cw - 2, y0 + ch, hp))
        self.N = len(self.bricks)
        self.w = World(gravity=(0, 0))
        self.w.walls = [Segment((-L, -L), (L, -L), 6, e=1), Segment((L, -L), (L, L), 6, e=1),
                        Segment((L, L), (-L, L), 6, e=1), Segment((-L, L), (-L, -L), 6, e=1)]
        self.speed = r.uniform(760, 900)
        a = -math.pi / 2 + r.uniform(-0.5, 0.5)
        self.w.b.add([0, 300], [math.cos(a) * self.speed, math.sin(a) * self.speed], 9, (255, 255, 255))
        self.every = int(r.integers(1, 3))
        self.broken = 0
        self.hook = str(r.choice(["Every broken brick = *+1 ball*" if self.every == 1 else f"Every *{self.every}* bricks = *+1 ball*",
                                  f"Can *1 ball* break *{self.N}* bricks?"]))
        self.headline = f"1 Ball vs {self.N} Bricks"
        self.thumb = f"1 vs {self.N}"

    def color(self, hp):
        return hsv(self.hue + hp / self.maxhp * 0.55, 0.8, 1.0)

    def update(self, dt):
        self.w.step(dt)
        b = self.w.b
        sp = np.linalg.norm(b.v, axis=1) + 1e-6
        b.v *= (self.speed / sp)[:, None]
        flat = np.abs(b.v[:, 1]) < 0.18 * self.speed
        if flat.any():
            b.v[flat, 1] = np.where(b.v[flat, 1] >= 0, 1, -1) * 0.25 * self.speed
        if not self.live:
            return
        for box, i in collide_boxes(b, self.bricks):
            box.hp -= 1
            cx = (box.x0 + box.x1) / 2
            self.note(cx, 0.6)
            if box.hp <= 0:
                box.alive = False
                self.broken += 1
                self.fx.burst([cx, (box.y0 + box.y1) / 2], self.color(1), n=14, speed=260, r=3, life=0.6, rng=self.rng,
                              spread=12)
                if self.broken % self.every == 0 and len(b) < 60:
                    k = int(self.rng.integers(len(b)))
                    a = self.rng.uniform(0.4, 1.0) * self.rng.choice([-1, 1])
                    v = b.v[k]
                    b.add(b.x[k], [v[0] * math.cos(a) - v[1] * math.sin(a), v[0] * math.sin(a) + v[1] * math.cos(a)], 9,
                          (255, 255, 255))
                    self.sound("pop", cx, 0.5)
        if self.broken >= self.N:
            self.finish(f"*ALL {self.N}* bricks gone!")

    def timeout(self):
        self.finish(f"*{self.N - self.broken}* bricks left...")

    def draw(self, cv):
        cv.rect(-380, -380, 380, 380, (220, 225, 240), 4)
        for k in self.bricks:
            if k.alive:
                cv.rect(k.x0, k.y0, k.x1, k.y1, self.color(k.hp))
                cv.label(str(k.hp), ((k.x0 + k.x1) / 2, (k.y0 + k.y1) / 2), 18, (15, 15, 20))
        b = self.w.b
        cv.circles(b.x, b.r, b.col)

    def counter(self):
        return f"Bricks: *{self.N - self.broken}*   Balls: *{len(self.w.b)}*"


# ====================================================================== 12. pendulum wave
class Pendulums(Sim):
    key = "pendulum"
    weight = 0.8
    emoji = "🌊"
    substeps = 1

    def setup(self):
        r = self.rng
        self.N = int(r.integers(14, 25))
        self.Tc = float(r.uniform(30, 38))
        self.max_t = self.Tc + 0.02
        K = int(r.integers(12, 19))
        self.T = self.Tc / (K + np.arange(self.N))
        self.A = r.uniform(0.45, 0.7)
        self.L = np.linspace(700, 190, self.N)
        self.piv = np.array([0.0, -370.0])
        self.prev = np.ones(self.N)
        self.trails = [deque(maxlen=9) for _ in range(self.N)]
        self.hook = str(r.choice([f"*{self.N}* pendulums, *1* perfect wave", "Watch them fall *back in sync*"]))
        self.headline = f"{self.N} Pendulums Make A Perfect Wave"
        self.thumb = "PERFECT SYNC"

    def pos(self):
        th = self.A * np.cos(2 * math.pi * self.t / self.T)
        return th, self.piv + self.L[:, None] * np.stack([np.sin(th), np.cos(th)], 1)

    def update(self, dt):
        th, p = self.pos()
        s = np.sign(th)
        cross = np.nonzero((s != self.prev) & (self.prev != 0))[0]
        self.prev = s
        for i in cross[:3]:
            self.note(float(p[i, 0]), 0.55, self.trk.mel.level(i / self.N))
        for i in range(self.N):
            self.trails[i].append(p[i].copy())

    def timeout(self):
        self.finish("Back in *PERFECT SYNC*!")

    def draw(self, cv):
        th, p = self.pos()
        for i in range(self.N):
            col = hsv(self.hue + i / self.N * 0.85)
            cv.line(self.piv, p[i], (70, 70, 85), 1.2)
            cv.trail(list(self.trails[i]), col, 8)
        cols = np.array([hsv(self.hue + i / self.N * 0.85) for i in range(self.N)], np.uint8)
        cv.circles(p, np.full(self.N, 12.0), cols)
        cv.circle(self.piv, 7, (230, 230, 240))

    def counter(self):
        return f"Time: *{self.t:4.1f}s*"


# ====================================================================== 13. escape the spinning polygon
class SpinEscape(Sim):
    key = "spin"
    weight = 1.1
    emoji = "🌀"
    substeps = 3

    def setup(self):
        r = self.rng
        sides = int(r.integers(5, 9))
        self.shape = {5: "Pentagon", 6: "Hexagon", 7: "Heptagon", 8: "Octagon"}[sides]
        edge = 2 * 250 * math.sin(math.pi / sides)
        self.poly = PolyWall(R=250, sides=sides, omega=float(r.choice([-1, 1]) * r.uniform(0.5, 1.1)), e=0.5, skip={0},
                             gap=r.uniform(42, 60) / edge)
        self.outer = CircleWall(R=ARENA, e=0.3)
        self.w = World(gravity=(0, 800), collide=True, e_ball=0.3, iters=2, drag=0.2)
        self.w.walls = [self.poly, self.outer]
        self.N = int(r.choice([400, 600, 800, 1000]))
        self.max_t = float(r.uniform(34, 44))
        rb = 5.5 if self.N <= 500 else 4.6
        a = r.uniform(0, 2 * math.pi, self.N)
        d = np.sqrt(r.uniform(0, 1, self.N)) * 170
        pts = np.stack([np.cos(a) * d, np.sin(a) * d], 1)
        cols = np.array([hsv(self.hue + ang / (2 * math.pi) * 0.9) for ang in a], np.uint8)
        self.w.b.add(pts, [0, 0], rb, cols, 0)
        self.esc = 0
        self.hook = str(r.choice([f"*{self.N:,}* balls in a spinning *{self.shape.lower()}*. How fast do they escape?",
                                  "One small door. How long until they're *all out*?"]))
        self.headline = f"{self.N:,} Balls Escape A Spinning {self.shape}"
        self.thumb = "ESCAPE!"

    def update(self, dt):
        self.w.step(dt)
        b = self.w.b
        if not self.live:
            return
        P = self.poly.verts()
        Q = np.roll(P, -1, 0)
        E = Q - P
        N = np.stack([-E[:, 1], E[:, 0]], 1)
        N /= np.linalg.norm(N, axis=1)[:, None]
        if np.dot(-P[0], N[0]) < 0:
            N = -N
        s = np.einsum("neb,eb->ne", b.x[:, None, :] - P[None], N).min(1)
        out = (s < -b.r) & (b.tag == 0)
        k = int(out.sum())
        if k:
            b.tag[out] = 1
            self.esc += k
            self.note(float(b.x[out][0, 0]), 0.5)
            if self.esc >= self.N:
                self.finish(f"*ALL {self.N:,}* escaped!")

    def timeout(self):
        self.finish(f"*{self.esc:,}* escaped!")

    def draw(self, cv):
        cv.circle((0, 0), ARENA, (90, 95, 120), 3)
        P = self.poly.verts()
        col = hsv(self.hue + 0.5, 0.5, 1.0)
        for k in range(self.poly.sides):
            a, c = P[k], P[(k + 1) % self.poly.sides]
            if k in self.poly.skip:
                g = self.poly.gap
                cv.line(a, a + (c - a) * (1 - g) / 2, col, 7)
                cv.line(a + (c - a) * (1 + g) / 2, c, col, 7)
                continue
            cv.line(a, c, col, 7)
        b = self.w.b
        cv.circles(b.x, b.r, b.col)

    def counter(self):
        return f"Escaped: *{self.esc:,}*/{self.N:,}"


SIMS = {c.key: c for c in (SplitBounce, GrowBall, PolyGrow, EscapeRings, Press, SandFill, Galton, ColorWar, Eater,
                           Gauntlet, Bricks, Pendulums, SpinEscape)}
