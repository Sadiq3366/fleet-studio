"""'One simple rule until the whole box is full' simulations.

Each one starts almost empty (1 ball, 1 band, 1 gear ...), multiplies by one rule you understand in a second and ends
completely full. Container shape, machine, sizes, colours, rule wording and music come from the seed.
"""
import math

import cv2
import numpy as np

import props
from draw import hsv, hsv_arr
from pile import Bar, Disc, Pile, Vessel
from scenes import Sim

PALETTES = [                                                   # strong, pure colours: they stay readable when full
    [(255, 45, 85), (255, 214, 10), (0, 224, 255), (60, 230, 60), (190, 70, 255), (255, 125, 0)],
    [(255, 40, 160), (255, 235, 40), (40, 120, 255), (0, 230, 160), (255, 95, 30)],
    [(0, 200, 255), (20, 255, 140), (255, 240, 60), (255, 70, 70), (140, 80, 255)],
    [(255, 60, 60), (255, 150, 20), (255, 230, 30), (70, 220, 70), (40, 150, 255), (170, 70, 255)],
    [(255, 80, 190), (120, 255, 60), (70, 110, 255), (255, 200, 0), (0, 235, 235)],
]
NICE = {"box": "box", "circle": "circle", "hexagon": "hexagon", "octagon": "octagon", "triangle": "triangle",
        "diamond": "diamond", "jar": "jar", "bulb": "light bulb", "bottle": "bottle", "heart": "heart", "star": "star"}


def rot(x, a):
    c, s = math.cos(a), math.sin(a)
    return np.asarray(x) @ np.array([[c, s], [-s, c]])


class Fill(Sim):
    """base: a container, balls that multiply, ends when the container is full."""
    substeps = 3
    glow_gain = 0.28
    shapes = ("box", "circle", "jar", "hexagon")
    T = (23, 29)                                                # seconds until it is full
    unit = "BALLS"
    thumb_start = 0.2
    swell = True
    machine_area = 0.0                                          # part of the box taken by the machine itself

    def setup(self):
        r = self.rng
        self.shape = str(r.choice(self.shapes))
        self.V = Vessel(self.shape, e=0.6)
        self.pal = np.array(PALETTES[int(r.integers(len(PALETTES)))], np.uint8)
        self.byage = r.random() < 0.4                           # colour by generation (bands) or confetti
        self.frame_col = hsv(self.hue, 0.55, 1.0)
        self.rb = float(r.uniform(6.6, 8.2) * (self.V.area / 4e5) ** 0.4)      # big boxes get bigger balls
        self.target = int(self.V.area * 0.93 / (math.pi * self.rb ** 2))
        self.T = float(r.uniform(*self.T))
        self.max_t = self.T + 12
        self.r0 = float(r.uniform(19, 25))
        self.P = Pile(self.V, (0, 620), e=0.55)
        self.n_hit = 0
        self.fullness, self._chk = 0.0, 0.0
        self.last_hit = 0.0
        self.build()

    def build(self):
        pass

    cap, batch = 1.35, 400                                      # most balls (times target), splits at once in the last gaps

    def start(self, x=(0, -200), v=(220, 0), n=1):
        for k in range(n):
            self.P.add([x[0] + k * 70 - (n - 1) * 35, x[1]], [v[0] * (1 if k % 2 == 0 else -1), v[1]], self.r0, self.pal[k % len(self.pal)], 0)

    def frame(self, dt):
        self.substeps = max(1, round(dt * 120))                 # same physics step for 30 and 60 fps
        super().frame(dt)

    def knocks(self, hits):
        """you hear the real contacts: hard ones play a note, soft ones only knock"""
        if not self.live or self.t - getattr(self, "kt", -1.0) < .05:
            return
        P = self.P
        best, at, n = 0.0, -1, len(P)
        for b, m, imp in hits:
            if len(m):
                j = int(imp.argmax())
                if imp[j] > best and m[j] < n:
                    best, at = float(imp[j]), int(m[j])
        pr = P.pairs
        if len(pr) and len(P.nc) == n and pr.max() < n:
            pr = pr[(P.nc[pr[:, 0]] < 3) | (P.nc[pr[:, 1]] < 3)][:300]
            if len(pr):
                q = np.hypot(*(P.v[pr[:, 0]] - P.v[pr[:, 1]]).T)
                j = int(q.argmax())
                if q[j] > best:
                    best, at = float(q[j]), int(pr[j, 0])
        if at < 0 or best < 90:
            return
        self.kt = self.t
        g = min(1.0, best / 700) * (1.0 if n < 40 else .6)
        x = float(P.x[at, 0])
        if g > .2 and self.rng.random() < (1.0 if n < 12 else .45):
            self.note(x, .25 + .5 * g)
        else:
            self.trk.tok(self.t, .25 + .5 * g, self.pan(x))

    def behind(self):
        """fewer balls than planned for this moment"""
        return self.live and len(self.P) < 0.8 * self.target ** min(1.0, self.t / self.T)

    def radius(self):
        """balls get smaller while there are more of them, until they have their final size."""
        u = min(1.0, math.log(max(1, len(self.P))) / math.log(self.target) * 1.35)
        return self.r0 + (self.rb - self.r0) * u

    def split(self, idx, k=2, kick=190, cool=0.3, up=0.0):
        """each ball in idx becomes k balls"""
        P, r = self.P, self.rng
        idx = np.unique(np.asarray(idx, int))
        u = self.t / self.T
        allowed = 3.5 * self.target ** min(1.0, u * 1.02) + 2
        room = int(min(self.target * self.cap, allowed) - len(P)) // (k - 1)
        idx = idx[P.cool[idx] <= 0]
        if room <= 0 or not len(idx):
            return 0
        if len(idx) > room:
            idx = r.choice(idx, room, replace=False)
        rad = self.radius()
        P.r[idx] = np.minimum(P.r[idx], rad)
        rep = np.repeat(idx, k - 1)
        a = r.uniform(0, 2 * math.pi, len(rep))
        d = np.stack([np.cos(a), np.sin(a)], 1)
        tag = P.tag[rep] + 1
        P.tag[idx] += 1
        P.v[idx] += r.normal(0, kick * 0.5, (len(idx), 2))
        new = P.add(P.x[rep] + d * rad * 1.1, P.v[rep] + d * kick + [0, -up], rad, self.paint(tag), tag, cool)
        P.col[idx] = self.paint(P.tag[idx])
        P.cool[idx] = cool
        P.cool[new] = cool * r.uniform(0.8, 1.3, len(new))
        self.n_hit += len(idx)
        self.last_hit = self.t
        x = float(P.x[idx[0], 0])
        self.note(x, 0.7, self.trk.mel.level(math.log(max(1, len(P))) / math.log(self.target)) if len(P) > 60 else None)
        if len(P) < 500 or r.random() < 0.15:
            self.fx.burst(P.x[idx[:3]].repeat(5, 0), P.col[idx[:1]][0], speed=260, r=2.6, life=0.4, rng=r)
        return len(new)

    def paint(self, tag):
        n = len(tag)
        i = tag if self.byage else self.rng.integers(0, len(self.pal), n)
        return self.pal[np.asarray(i) % len(self.pal)]

    def machine(self, hits, dt):
        pass

    def update(self, dt):
        hits = self.P.step(dt)
        self.knocks(hits)
        if not self.live:
            self.P.v *= 1 - 2 * dt
            for b in self.P.bodies:
                b.vel = np.zeros(2)
            return
        self.machine(hits, dt)
        P = self.P
        P.r += (np.minimum(P.r, self.radius()) - P.r) * min(1.0, 3 * dt)       # everyone shrinks together
        P.g[1] = self.gravity() if P.g[1] else 0
        self._chk -= dt
        if self._chk <= 0:
            self._chk = 0.15
            self.fullness = self.V.full(P.x, P.r) + self.machine_area
            if self.fullness > 0.975:
                self.finish(f"*{len(P):,}* {self.unit}!")
            elif self.t > self.T and self.swell:                # last gaps: every ball may split, all swell a little
                if len(P) < self.target * (self.cap - .05):
                    free = np.nonzero(P.nc < 5)[0] if len(P.nc) == len(P) else np.arange(len(P))
                    P.cool[free] = 0
                    self.split(free[:self.batch], 2, cool=0.3)
                self.rb = min(self.rb * 1.01, 12)
                P.r = np.maximum(P.r, self.rb)

    def gravity(self):
        return 620 * (1 - 0.8 * min(1.0, self.fullness))        # a full container does not get crushed by its own weight

    def timeout(self):
        self.finish(f"*{len(self.P):,}* {self.unit}!")

    def back(self, cv):
        cv.poly(self.V.pts, (9, 11, 17), fill=True)

    def balls(self, cv):
        cv.circles(self.P.x, self.P.r, self.P.col)

    def front(self, cv):
        cv.poly(self.V.pts, tuple(int(c * 0.35) for c in self.frame_col), 16)
        cv.poly(self.V.pts, self.frame_col, 7)

    def draw(self, cv):
        self.back(cv)
        self.balls(cv)
        self.front(cv)

    def counter(self):
        return f"{self.unit.capitalize()}\n*{len(self.P):,}*"

    def thumb_words(self):
        return f"1 {self.unit.rstrip('S')}", f"{len(self.P):,} {self.unit}"

    def info(self):
        self.headline = self.headline or self.head(len(self.P))
        d = super().info()
        d["thumb"] = f"{len(self.P):,} {self.unit}"
        return d

    def head(self, n):
        return f"1 Ball Becomes {n:,}"


# ====================================================================== 1. saw
class SawFill(Fill):
    key = "saw"
    weight = 1.5
    emoji = "🪚"
    shapes = ("box", "jar", "box", "pot")

    def build(self):
        r = self.rng
        self.R = float(r.uniform(66, 88))
        self.lim = 270 - self.R * 0.3
        self.saw = Disc((r.uniform(-150, 150), 392 - self.R - 7), self.R, omega=float(r.choice([-1, 1]) * r.uniform(9, 13)), kick=430)
        self.saw.vel[0] = float(r.choice([-1, 1]) * r.uniform(110, 190))
        self.P.bodies = [self.saw]
        self.k = int(r.choice([2, 3]))
        n = {2: "TWO", 3: "THREE"}[self.k]
        self.hook = str(r.choice([f"Every *SAW* hit cuts it into {n}\nCan it *FILL* the {NICE.get(self.shape, self.shape)}?",
                                  f"1 ball. 1 *SAW*.\nHow many can the {NICE.get(self.shape, self.shape)} *HOLD*?"]))
        self.scol = tuple(int(c) for c in self.pal[int(r.integers(len(self.pal)))])
        self.start((r.uniform(-200, 200), -240), (r.uniform(150, 300), 0))

    def machine(self, hits, dt):
        s = self.saw
        if abs(s.c[0]) > self.lim:
            s.vel[0] = -math.copysign(abs(s.vel[0]), s.c[0])
        for b, m, imp in hits:
            if b is s:
                self.split(m, self.k, up=120)
        P = self.P
        self.V.e = 0.97 if len(P) < 60 else 0.6
        if self.behind():                                       # they roll towards the saw
            m = P.cool <= 0
            P.v[m, 0] += np.sign(s.c[0] - P.x[m, 0]) * 900 * dt
            near = m & (np.abs(P.x[:, 0] - s.c[0]) < 2.2 * self.R)
            P.v[near] += (s.c - P.x[near]) * 9 * dt

    def front(self, cv):
        cv.sprite(props.get("saw", 2 * (self.R + 6) * cv.L.s, self.scol), self.saw.c, self.saw.angle)
        super().front(cv)

    def head(self, n):
        return f"One Saw Turns 1 Ball Into {n:,}"


# ====================================================================== 2. spring bumpers
class Bumpers(Fill):
    key = "bumper"
    weight = 1.4
    emoji = "💥"
    shapes = ("circle", "octagon", "hexagon", "box")

    def build(self):
        r = self.rng
        self.V.e = 0.95
        self.P.g[:] = 0
        self.P.min_speed = 330
        self.P.e = 0.9
        self.P.calm = 1.2
        n = int(r.integers(3, 6))
        self.om = float(r.choice([0, 0.25, -0.25, 0.4]))
        self.bars = []
        for k in range(n):
            self.bars.append([2 * math.pi * k / n + 0.3, Bar((0, 0), (1, 0), 20, kick=160), 0.0])
        self.P.bodies = [b[1] for b in self.bars]
        self.L, self.D = 88.0, 232.0 if self.shape != "hexagon" else 205.0
        self.place(0)
        self.k = int(r.choice([2, 2, 3]))
        w = {2: "DOUBLES", 3: "TRIPLES"}[self.k]
        self.hook = str(r.choice([f"Every *BUMPER* hit *{w}* it\nCan they *FILL* the {NICE[self.shape]}?",
                                  f"{n} bumpers. 1 ball.\nEvery hit *{w}* it"]))
        a = r.uniform(0, 6.28)
        self.start((0, 0), (420 * math.cos(a), 420 * math.sin(a)))

    def place(self, dt):
        for q in self.bars:
            q[0] += self.om * dt
            q[2] *= max(0.0, 1 - 9 * dt)
            u = np.array([math.cos(q[0]), math.sin(q[0])])
            w = np.array([-u[1], u[0]])
            c = u * (self.D + 26 * q[2])
            q[1].a, q[1].b = c - w * self.L, c + w * self.L

    def machine(self, hits, dt):
        self.place(dt)
        for b, m, imp in hits:
            for q in self.bars:
                if q[1] is b and self.split(m, self.k, kick=150, cool=0.35):
                    q[2] = 1.0

    def front(self, cv):
        for a, b, hit in self.bars:
            u = np.array([math.cos(a), math.sin(a)])
            w = np.array([-u[1], u[0]])
            c0 = (b.a + b.b) / 2
            d, _ = self.V.at(u[None] * np.arange(int(self.D), 420, 4)[:, None])
            end = u * (self.D + 4 * max(1, int((d > 4).sum())))
            z = [c0 + (end - c0) * t + w * (13 if i % 2 else -13) * (0 < i < 8) for i, t in enumerate(np.linspace(0, 1, 9))]
            cv.poly(z, (150, 158, 175), 5, closed=False)
            cv.line(b.a, b.b, (70, 74, 88), 26)
            cv.line(b.a, b.b, (255, 255, 255) if hit < 0.3 else self.frame_col, 18)
        super().front(cv)

    def head(self, n):
        return f"{len(self.bars)} Bumpers Turn 1 Ball Into {n:,}"


# ====================================================================== 3. laser
class Laser(Fill):
    key = "laser"
    weight = 1.4
    emoji = "⚡"
    shapes = ("star", "heart", "circle", "diamond", "bulb", "triangle")

    def build(self):
        r = self.rng
        self.V.e = 0.8
        self.beams = int(r.choice([1, 2]))
        self.gens = math.log2(self.target)
        self.om = float(r.choice([-1, 1])) * math.pi / self.beams / (self.T / (self.gens + 1.0))
        self.a = float(r.uniform(0, 3.1))
        self.c = {"heart": (0, -20), "triangle": (0, 130), "star": (0, 25), "bulb": (0, -80)}.get(self.shape, (0, 0))
        self.lcol = (255, 40, 70) if r.random() < 0.6 else (40, 255, 120)
        self.hook = str(r.choice([f"The *LASER* cuts every ball in two\nCan it *FILL* the {NICE[self.shape]}?",
                                  f"Every time the *LASER* passes\nthe balls *DOUBLE*"]))
        self.start((self.c[0] + 60, self.c[1] - 60), (200, 0))
        self.frame_col = (235, 240, 255)

    def machine(self, hits, dt):
        P = self.P
        step = self.om * dt
        d = P.x - self.c
        for k in range(self.beams):
            a = self.a + k * math.pi / self.beams
            s0 = np.sign(-math.sin(a) * d[:, 0] + math.cos(a) * d[:, 1])
            s1 = np.sign(-math.sin(a + step) * d[:, 0] + math.cos(a + step) * d[:, 1])
            m = np.nonzero(s0 != s1)[0]
            if len(m):
                self.split(m, 2, kick=120, cool=0.5 * math.pi / self.beams / abs(self.om))
        self.a += step

    def front(self, cv):
        for k in range(self.beams):
            a = self.a + k * math.pi / self.beams
            u = np.array([math.cos(a), math.sin(a)])
            t = np.arange(0, 460, 4)
            ends = []
            for sg in (-1, 1):
                sd, _ = self.V.at(np.array(self.c) + sg * u * t[:, None])
                ends.append(np.array(self.c) + sg * u * t[max(1, int(np.argmax(sd < 3)) if (sd < 3).any() else len(t) - 1)])
            cv.line(ends[0], ends[1], tuple(int(c * 0.45) for c in self.lcol), 13)
            cv.line(ends[0], ends[1], self.lcol, 7)
            cv.line(ends[0], ends[1], (255, 255, 255), 2.5)
        cv.circle(self.c, 24, (52, 56, 70))
        cv.circle(self.c, 24, (150, 158, 175), 4)
        cv.circle(self.c, 10, self.lcol)
        super().front(cv)

    def head(self, n):
        return f"A Laser Cuts 1 Ball Into {n:,}"


# ====================================================================== 4. crusher
class Crusher(Fill):
    key = "crusher"
    weight = 1.5
    emoji = "🔨"
    shapes = ("box",)

    def build(self):
        r = self.rng
        self.hw = float(r.uniform(230, 290))
        self.h = 120.0
        self.y0 = -265.0
        self.y, self.vy, self.state, self.wait = self.y0, 0.0, "up", 1.0
        self.slams = 0
        self.k = 3
        self.n0 = int(r.integers(1, 4))
        self.style = int(r.integers(0, 3))
        self.hook = str(r.choice(["Every *CRUSHED* ball becomes THREE\nHow many can it *HANDLE*?",
                                  "Every *SLAM* splits them into 3\nuntil the box is *FULL*"]))
        self.start((0, 100), (90, 0), self.n0)
        self.shake = 0.0
        self.machine_area = 2 * self.hw * self.h / self.V.area * 0.88

    def slab(self):
        """push balls out of the moving block; returns balls under its face"""
        P, hw, h = self.P, self.hw, self.h
        dx, dy = P.x[:, 0], P.x[:, 1] - self.y
        ox = hw + P.r - np.abs(dx)
        ot = dy + h / 2 + P.r                                   # depth measured from the top face
        ob = h / 2 + P.r - dy                                   # from the bottom face
        m = (ox > 0) & (ot > 0) & (ob > 0)
        if not m.any():
            return np.zeros(0, int)
        side = m & (ox < ob) & (ox < ot)
        bot = m & ~side & (dy > 0)
        top = m & ~side & ~bot
        P.x[side, 0] += np.sign(dx[side]) * ox[side]
        P.v[side, 0] = np.sign(dx[side]) * np.maximum(80, np.abs(P.v[side, 0]))
        P.x[bot, 1] += ob[bot]
        P.v[bot, 1] = np.maximum(P.v[bot, 1], self.vy)
        P.x[top, 1] -= ot[top]
        P.v[top, 1] = np.minimum(P.v[top, 1], self.vy)
        return np.nonzero(bot)[0]

    def machine(self, hits, dt):
        P = self.P
        under = self.slab()
        self.shake *= max(0.0, 1 - 8 * dt)
        if self.state == "up":
            self.vy = -420.0 if self.y > self.y0 else 0.0
            self.y = max(self.y0, self.y + self.vy * dt)
            self.wait -= dt
            if self.wait <= 0 and self.y <= self.y0:
                self.state, self.vy = "down", 0.0
        else:
            self.vy = min(1500.0, self.vy + 4200 * dt)
            self.y += self.vy * dt
            floor = 385 - self.h / 2 - 2 * self.radius() * 1.02
            heap = len(under) > 10 and self.vy > 100 and (P.x[under, 1].max() > 385 - 4 * self.radius() or len(under) > 60)
            if self.y >= floor or heap:
                self.y = min(self.y, floor)
                zone = np.nonzero((np.abs(P.x[:, 0]) < self.hw + P.r) & (P.x[:, 1] > self.y))[0]
                P.cool[zone] = 0
                big = np.nonzero(np.abs(P.x[:, 1] - self.y) < 5000)[0] if len(P) < 60 else zone
                P.cool[big] = 0
                self.split(big, self.k, kick=330, cool=0.2, up=260)
                self.slams += 1
                self.shake = 1.0
                self.sound("boom", 0, 0.8)
                self.state, self.wait = "up", max(0.35, 1.0 - self.slams * 0.06)
                self.vy = -300.0

    def gravity(self):
        return 900 * (1 - 0.75 * min(1.0, self.fullness))

    def front(self, cv):
        hw, h, y = self.hw, self.h, self.y + (math.sin(self.t * 90) * 5 * self.shake)
        for x in np.arange(-384, y - h / 2, 26):                # chain
            cv.circle((0, x), 11, (135, 140, 152), 5)
        base = [(96, 102, 116), (120, 92, 60), (70, 96, 92)][self.style]
        cv.rect(-hw, y - h / 2, hw, y + h / 2, tuple(int(c * 0.55) for c in base))
        cv.rect(-hw + 8, y - h / 2 + 8, hw - 8, y + h / 2 - 26, base)
        cv.rect(-hw + 8, y - h / 2 + 8, hw - 8, y - h / 2 + 18, tuple(min(255, int(c * 1.4)) for c in base))
        for x in np.linspace(-hw + 30, hw - 30, 7):
            cv.circle((x, y - h / 2 + 34), 7, (34, 36, 44))
            cv.circle((x - 1.5, y - h / 2 + 32), 4.5, (205, 210, 220))
        n = 12
        for k in range(n):                                      # hazard strip on the crushing face
            a, b = -hw + 2 * hw * k / n, -hw + 2 * hw * (k + 1) / n
            m = (a + b) / 2
            cv.rect(a, y + h / 2 - 22, b, y + h / 2, (255, 205, 20))
            cv.poly([(a, y + h / 2), (m, y + h / 2), (min(hw, m + 12), y + h / 2 - 22), (a + 12, y + h / 2 - 22)], (20, 20, 22), fill=True)
        cv.label("x3", (0, y + 4), 52, (255, 255, 255))
        super().front(cv)

    def counter(self):
        return f"Balls\n*{len(self.P):,}*"

    def thumb_words(self):
        return (f"{self.n0} BALL" + "S" * (self.n0 > 1)), f"{len(self.P):,} BALLS"

    def head(self, n):
        return f"A Giant Crusher Makes {n:,} Balls"


# ====================================================================== 5. hourglass that flips
class Flip(Fill):
    key = "flip"
    weight = 1.3
    emoji = "⏳"
    shapes = ("hourglass",)

    def build(self):
        r = self.rng
        self.k = 3
        self.flips = 0
        self.nf = 7
        self.target = self.k ** self.nf
        self.rb = math.sqrt(self.V.area * 0.90 / (math.pi * self.target))
        self.r0 = 20.0
        self.gap = self.T / (self.nf + 0.6)
        self.ang, self.goal, self.next = 0.0, 0.0, 2.0
        self.P.iters, self.P.buoy, self.byage = 6, 0.4, False
        self.V.e = 0.3
        self.hook = str(r.choice(["Every *FLIP* splits every ball in 3\nHow many can the hourglass *HOLD*?",
                                  "*FLIP* = x3\nHow many flips until it's *FULL*?"]))
        self.start((0, 200), (60, 0))
        self.max_t = self.T + 8

    def machine(self, hits, dt):
        if self.t > self.next and self.flips < self.nf:
            self.next = self.t + self.gap
            self.goal += math.pi
            self.flips += 1
            P = self.P
            P.cool[:] = 0
            self.r_next = max(self.rb, self.r0 * (self.rb / self.r0) ** (self.flips / 4.5))
            P.r[:] = self.r_next
            self.split(np.arange(len(P)), self.k, kick=170, cool=0)
            self.sound("whoosh", 0, 0.35)
        d = self.goal - self.ang
        self.ang += d * min(1.0, 7 * dt)
        g = 800.0
        self.P.g[:] = (g * math.sin(self.ang), g * math.cos(self.ang))

    def radius(self):
        return getattr(self, "r_next", self.r0)

    def split(self, idx, k=2, **kw):
        t, self.t = self.t, 1e9                                 # exactly x3 every time
        target, self.target = self.target, 10 ** 9
        pal_t = self.trk
        self.t = t
        T, self.T = self.T, 1e-6
        try:
            return super().split(idx, k, **kw)
        finally:
            self.T, self.target, self.trk = T, target, pal_t

    def update(self, dt):
        if not self.live:
            return
        hits = self.P.step(dt)
        self.machine(hits, dt)
        if self.flips >= self.nf and self.t > self.next - self.gap + 0.9:
            self.P.r *= 1 + 0.02 * dt
            self.P.g *= 0.4
            self.fullness = self.V.full(self.P.x, self.P.r)
        if self.fullness > 0.975:
            self.finish(f"*{len(self.P):,}* BALLS!")

    def draw(self, cv):
        a = self.ang
        z = 1 - 0.2 * abs(math.sin(a))                          # a little smaller while it turns: stays clear of the text
        pts = rot(self.V.pts, -a) * z
        cv.poly(pts, (9, 11, 17), fill=True)
        cv.circles(rot(self.P.x, -a) * z, self.P.r * z, self.P.col)
        cv.poly(pts, tuple(int(c * 0.35) for c in self.frame_col), 16)
        cv.poly(pts, self.frame_col, 7)
        for sg in (-1, 1):
            q = rot([(-322, sg * 392), (322, sg * 392)], -a) * z
            cv.line(q[0], q[1], (120, 72, 30), 26)
            cv.line(q[0], q[1], (205, 135, 62), 14)

    def counter(self):
        return f"Flips: {self.flips}\n*{len(self.P):,}*\nball{'s' * (len(self.P) > 1)}"

    def head(self, n):
        return f"One Hourglass, {n:,} Balls"


# ====================================================================== 6. bowling pins in a funnel
class Pins(Fill):
    key = "pins"
    weight = 1.2
    emoji = "🎳"
    shapes = ("funnel",)
    thumb_start = 0.4

    def build(self):
        r = self.rng
        dx = float(r.uniform(20, 24))
        pts = []
        y, row = 118.0, 0
        while y > -352:
            w = 420 - (y + 385) * 325 / 575 - 22
            for x in np.arange(-int(w / dx), int(w / dx) + 1) * dx + (dx / 2 if row % 2 else 0):
                if abs(x) < w:
                    pts.append((x, y))
            y -= dx * 1.28
            row += 1
        self.pins = np.array(pts)
        self.N = self.left = len(pts)
        self.dx = dx
        self.up = np.ones(self.N, bool)
        self.V.e = 0.9
        self.P.g[:] = (0, 150)
        self.P.min_speed = 260
        self.P.calm = 0.4
        self.target = self.N
        self.T = float(r.uniform(16, 20))
        self.max_t = 34
        self.pcol = tuple(int(c) for c in self.pal[0])
        self.hook = str(r.choice(["Every pin becomes 3 *BALLS*\nCan they *FILL* the funnel?",
                                  f"*{self.N}* pins. 1 ball.\nCan it knock them *ALL*?"]))
        self.ball = self.P.add([0, 360], [40, -700], 17, (90, 255, 40), 99)

    def update(self, dt):
        P = self.P
        P.step(dt)
        if not self.live:
            return
        if self.left:
            from scipy.spatial import cKDTree
            live = np.nonzero(self.up)[0]
            d, k = cKDTree(self.pins[live]).query(P.x, distance_upper_bound=40)
            hit = np.nonzero(d < P.r + self.dx * 0.42)[0]
            quota = max(0, int(1 + self.N ** min(1.0, 0.1 + self.t / self.T)) - (self.N - self.left))
            j, first = np.unique(live[k[hit]], return_index=True)
            h = hit[first]
            if len(j):
                n = P.x[h] - self.pins[j]
                n /= np.linalg.norm(n, axis=1)[:, None] + 1e-6
                P.v[h] += n * np.maximum(0, -2 * (P.v[h] * n).sum(1))[:, None]
            j = j[:quota]
            if len(j):
                self.up[j] = False
                self.left -= len(j)
                j3 = np.repeat(j, 3)
                a = self.rng.uniform(-math.pi * 0.95, -0.05 * math.pi, len(j3))
                u = np.stack([np.cos(a), np.sin(a)], 1)
                P.add(self.pins[j3] + u * 5, u * 420, self.dx * 0.25, self.paint(np.arange(len(j3))), 1)
                self.note(float(self.pins[j[0], 0]), 0.6, self.trk.mel.level(1 - self.left / self.N))
        P.v[0, 1] -= 420 * dt if P.x[0, 1] > 150 else 0         # the green ball always comes back up
        g = 1 - self.left / self.N                              # the fewer pins, the bigger the balls
        self.rfin = getattr(self, "rfin", math.sqrt(self.V.area * 0.86 / (math.pi * 3 * self.N)))
        want = self.dx * 0.25 + (self.rfin - self.dx * 0.25) * g ** 2
        P.r[1:] += (want - P.r[1:]) * min(1.0, 2.5 * dt)
        P.min_speed = 260 if self.left else 0
        P.g[1] = 150 + 350 * g ** 2
        if not self.left:
            P.calm = 1.5
            self.fullness = self.V.full(P.x, P.r)
            self.rfin *= 1 + 0.04 * dt
            if self.fullness > 0.97:
                self.finish(f"*{len(P):,}* BALLS!")

    def timeout(self):
        self.finish(f"*{len(self.P):,}* BALLS!")

    def balls(self, cv):
        q = self.pins[self.up]
        im = props.get("pin", self.dx * 1.32 * cv.L.s, self.pcol)
        for p in q:
            cv.sprite(im, p)
        cv.circles(self.P.x, self.P.r, self.P.col)

    def counter(self):
        return f"Pins left: {self.left:,}\n*{len(self.P):,}*\nballs"

    def thumb_words(self):
        return f"{self.N} PINS", f"{len(self.P):,} BALLS"

    def info(self):
        self.headline = f"1 Ball vs {self.N} Pins"
        d = super().info()
        d["thumb"] = f"{len(self.P):,} BALLS"
        return d


# ====================================================================== 7. rainbow paint
class Paint(Sim):
    key = "paint"
    weight = 1.1
    emoji = "🌈"
    glow_gain = 0.2
    substeps = 6
    thumb_start = 1.9
    Q = 2.4                                                     # picture cells per unit

    def setup(self):
        r = self.rng
        self.shape = str(r.choice(["circle", "heart", "star", "hexagon", "box", "octagon"]))
        self.V = Vessel(self.shape, e=1.0)
        n = int(2 * self.V.H * self.Q)
        self.tex = np.zeros((n, n, 3), np.uint8)
        self.cov = np.zeros((n // 8, n // 8), np.uint8)
        m = cv2.resize(self.V.mask.astype(np.uint8), (n // 8, n // 8), interpolation=cv2.INTER_AREA)
        self.need = m > 0
        self.rad = float(r.uniform(26, 34))
        self.x = np.array([0.0, 20.0])
        a = r.uniform(0, 6.28)
        self.sp = 720.0
        self.v = np.array([math.cos(a), math.sin(a)]) * self.sp
        self.pct, self.bounces, self.h = 0.0, 0, self.hue
        self.speedh = float(r.uniform(0.25, 0.5))
        self.T = float(r.uniform(20, 24))
        self.max_t = self.T + 8
        self.hook = str(r.choice([f"Every bounce makes the brush *BIGGER*\nCan it paint *100%*?",
                                  f"1 ball paints the whole {NICE[self.shape]}\nHow long until *100%*?"]))
        self.headline = f"Painting {'An' if self.shape == 'octagon' else 'A'} {NICE[self.shape].title()} To 100%"
        self.thumb = "100%"
        self._chk = 0

    def update(self, dt):
        if not self.live:
            return
        self.v[1] += 260 * dt
        if self.t <= self.T:
            self.v *= self.sp / (np.linalg.norm(self.v) + 1e-9)
        self.x += self.v * dt
        final = self.t > self.T                                 # finale: the brush swallows the corners that are left
        if final:
            self.rad += (150 + 900 * (self.t - self.T)) * dt
            self.v *= max(0.0, 1 - 6 * dt)
        m, n, dep = self.V.touch(self.x[None], np.array([self.rad * 0.92]))
        if len(m) and not final:
            self.x += n[0] * dep[0]
            vn = float(self.v @ n[0])
            if vn < 0:
                a = self.rng.normal(0, 0.28)
                self.v -= 2 * vn * n[0]
                self.v = rot(self.v, a)
                if self.v @ n[0] < 60:
                    self.v += n[0] * 150
                self.bounces += 1
                self.rad = min(120, self.rad * 1.022 + 0.3)
                self.note(float(self.x[0]), 0.8)
        self.h += self.speedh * dt
        Q, H = self.Q, self.V.H
        c = (int((self.x[0] + H) * Q * 16), int((self.x[1] + H) * Q * 16))
        for f in (np.linspace(1, 0.02, 60) if final else (1.0, 0.8, 0.6, 0.4, 0.2)):     # rainbow rings inside the brush
            cv2.circle(self.tex, c, int(self.rad * f * Q * 16), hsv(self.h + (1 - f) * (0.5 + (self.rad / 260 if final else 0)), 0.88, 1.0), -1, cv2.LINE_AA, 4)
        cv2.circle(self.cov, (int(c[0] / 8 / 16), int(c[1] / 8 / 16)), int(self.rad * Q / 8), 1, -1)
        self._chk += 1
        if self._chk % 12 == 0:
            self.pct = float((self.cov[self.need] > 0).mean())
            if self.pct > 0.9985:
                self.pct = 1.0
                self.finish("*100%* PAINTED!")

    def timeout(self):
        self.finish(f"*{self.pct * 100:.1f}%* PAINTED!")

    def draw(self, cv):
        cv.poly(self.V.pts, (9, 11, 17), fill=True)
        cv.texture(self.tex, self.V.H, self.V.pts)
        if self.live:
            cv.circle(self.x, self.rad, (255, 255, 255), 4)
        cv.poly(self.V.pts, (255, 255, 255), 8)

    def counter(self):
        return f"Painted\n*{self.pct * 100:.1f}%*"

    def thumb_words(self):
        return getattr(self, "w0", "5%"), f"{self.pct * 100:.0f}%"

    def frame(self, dt):
        super().frame(dt)
        if not hasattr(self, "w0") and self.t >= self.thumb_start:
            self.pct = float((self.cov[self.need] > 0).mean())
            self.w0 = f"{self.pct * 100:.1f}%"


# ====================================================================== 8. gears
class Gears(Sim):
    key = "gears"
    weight = 1.2
    emoji = "⚙️"
    glow_gain = 0.15
    thumb_start = 0.2
    R = 395.0

    def setup(self):
        r = self.rng
        self.max_t = 40
        self.T = float(r.uniform(21, 26))
        self.metal = [((235, 170, 45), (205, 120, 40)), ((90, 205, 255), (60, 140, 235)), ((255, 120, 150), (230, 70, 90)),
                      ((120, 235, 140), (50, 180, 110))][int(r.integers(4))]
        mod = 5.2                                               # tooth size: teeth = radius / mod * 2 -> they mesh
        self.g = [dict(c=np.zeros(2), r=float(r.uniform(52, 66)), s=1, p=-1, t=0.0, a=0.0)]
        grid, tries = [], 0
        C, RR = [self.g[0]["c"]], [self.g[0]["r"]]
        sizes = list(np.sort(r.uniform(12, 78, 520))[::-1])
        for q in sizes:                                         # big ones first, then the gaps
            ok = None
            for _ in range(110):
                p = int(r.integers(len(C)))
                a = r.uniform(0, 6.283)
                c = C[p] + (RR[p] + q) * np.array([math.cos(a), math.sin(a)])
                if math.hypot(*c) + q > self.R - 5:
                    continue
                d = np.hypot(*(np.array(C) - c).T) - np.array(RR) - q
                d[p] = 9
                if d.min() > 3.5:
                    ok = (c, p)
                    break
            if ok:
                C.append(ok[0])
                RR.append(q)
                self.g.append(dict(c=ok[0], r=float(q), s=-self.g[ok[1]]["s"], p=ok[1], a=float(r.uniform(0, 6.28))))
        depth = [0]
        for g in self.g[1:]:
            depth.append(depth[g["p"]] + 1)
        order = np.argsort(np.array(depth) + r.uniform(0, 1.6, len(depth)), kind="stable")
        n = len(order)
        t = np.empty(n)
        t[order] = 0.8 + self.T * (np.log1p(np.arange(n) / 2.2) / math.log1p(n / 2.2))
        for i, g in enumerate(self.g):
            g["t"] = max(float(t[i]), 0 if g["p"] < 0 else self.g[g["p"]]["t"] + 0.05)
            g["m"] = int(r.integers(0, 2))
            g["teeth"] = max(8, int(round(g["r"] / mod * 1.15)))
        self.g[0]["t"] = 0.0
        self.N = n
        self.on = 1
        self.ring = 0.0
        self.hook = str(r.choice([f"Every new gear makes the next one *TURN*\nCan they move the *RING*?",
                                  "Add gears until the circle is *FULL*\nCan it turn the *RING*?"]))
        self.headline = f"{n} Gears Turn One Ring"
        self.thumb = f"{n} GEARS"

    def update(self, dt):
        w = 60 * (1.4 + (2.2 if not self.live else 0.8 * self.t / self.T))
        for g in self.g:
            if g["t"] <= self.t:
                g["a"] += g["s"] * w / g["r"] * dt * min(1.0, (self.t - g["t"]) * 2)
        if not self.live:
            self.ring += 0.35 * dt
            return
        on = sum(g["t"] <= self.t for g in self.g)
        if on > self.on:
            self.note(float(self.g[on - 1]["c"][0]), 0.6, self.trk.mel.level(on / self.N))
            self.on = on
        if on >= self.N and self.t > max(g["t"] for g in self.g) + 0.5:
            self.finish(f"*{self.N}* GEARS - IT TURNS!")

    def draw(self, cv):
        gold = self.metal if True else None
        cv.circle((0, 0), self.R, (9, 10, 14))
        for g in self.g:
            k = self.t - g["t"]
            if k < -0.6:
                continue
            pop = min(1.0, (k + 0.6) / 0.35)
            col = gold[g["m"]] if k >= 0 else (92, 98, 112)
            size = 2 * (g["r"] + 2.2) * (0.5 + 0.5 * pop) * cv.L.s
            cv.sprite(props.get("gear", size, tuple(col), g["teeth"], g["teeth"] % 3), g["c"], g["a"])
        col = self.metal[0] if not self.live else (120, 126, 140)
        cv.circle((0, 0), self.R + 7, col, 12)
        for k in range(48):
            a = self.ring + k * 2 * math.pi / 48
            cv.line(((self.R + 2) * math.cos(a), (self.R + 2) * math.sin(a)), ((self.R - 7) * math.cos(a), (self.R - 7) * math.sin(a)), col, 9)

    def counter(self):
        return f"Gears\n*{self.on}*"

    def thumb_words(self):
        return f"1 GEAR", f"{self.on} GEARS"


# ====================================================================== 9. balloons
class Balloons(Fill):
    key = "balloon"
    weight = 1.2
    emoji = "🎈"
    thumb_start = 0.04
    shapes = ("circle", "octagon", "box")
    unit = "BALLOONS"
    T = (22, 27)
    glow_gain = 0.15

    def build(self):
        r = self.rng
        self.P.g[:] = (0, -60)
        self.P.calm = 1.5
        self.P.e = 0.7
        self.rb = 17.0
        self.target = int(self.V.area * 0.92 / (math.pi * 21 ** 2))
        self.r0 = 34.0
        self.arm = float(r.uniform(0, 6.28))
        self.om = float(r.choice([-1, 1]) * r.uniform(1.0, 1.4))
        self.cols = [tuple(int(c) for c in p) for p in self.pal]
        self.popped = 0
        self.hook = str(r.choice(["Every *POP* makes two new balloons\nCan they *FILL* the " + NICE[self.shape] + "?",
                                  "The *NEEDLE* pops one, TWO come back\nWho *WINS*?"]))
        self.start((0, 60), (120, 0), 2)
        self.P.tag[:] = [0, 1]
        self.P.cool[:] = 0.6                                    # both are seen whole before the first pop
        self.tip = np.zeros(2)

    def paint(self, tag):
        return self.pal[np.asarray(tag) % len(self.pal)]

    def machine(self, hits, dt):
        P, r = self.P, self.rng
        self.arm += self.om * (1 + 0.8 * self.t / self.T) * dt
        u = np.array([math.cos(self.arm), math.sin(self.arm)])
        self.tip = u * 250
        t = np.clip((P.x @ u), 30, 262)
        d = np.hypot(*(P.x - t[:, None] * u).T)
        m = np.nonzero((d < P.r + 2) & (P.cool <= 0))[0]
        cap = 4 * self.target ** min(1.0, self.t / self.T * 1.05) + 3
        if len(m) and len(P) < min(cap, self.target * 1.3):
            m = m[:6]
            for k in m:
                self.fx.burst(P.x[k], P.col[k], n=14, speed=330, r=4.5, life=0.45, rng=r, spread=P.r[k] * 0.5)
                self.sound("pop", float(P.x[k, 0]), 0.6)
            self.popped += len(m)
            rep = np.repeat(m, 1 if len(P) < 2 else 2 if len(P) > 12 else 1)
            a = r.uniform(0, 6.28, len(rep))
            rr = r.uniform(15, 30, len(rep)) if len(P) > 8 else r.uniform(26, 36, len(rep))
            tag = r.integers(0, len(self.pal), len(rep))
            new = P.add(P.x[rep] + np.stack([np.cos(a), np.sin(a)], 1) * 24, np.stack([np.cos(a), np.sin(a)], 1) * 240, rr, self.paint(tag), tag, 0.7)
            P.cool[m] = 0.7
            P.tag[m] = r.integers(0, len(self.pal), len(m))
            P.col[m] = self.paint(P.tag[m])
            self.note(float(P.x[m[0], 0]), 0.55)
        if self.behind():
            m = P.cool <= 0
            P.v[m] += (self.tip * 0.7 - P.x[m]) * 2.4 * dt

    def update(self, dt):
        rr = self.P.r.copy()
        super().update(dt)
        if self.live and len(self.P.r) >= len(rr):              # balloons keep their own sizes
            self.P.r[:len(rr)] = rr * (1.0 + (0.05 * dt if self.t > self.T * 0.9 else 0))

    def gravity(self):
        return -60

    def balls(self, cv):
        for k in np.argsort(-self.P.r):
            p, q = self.P.x[k], self.P.r[k]
            cv.sprite(props.get("balloon", q * 2.42 * cv.L.s, tuple(int(c) for c in self.P.col[k])), p + [0, q * 0.12],
                      float(np.clip(self.P.v[k, 0] * 0.0012, -0.35, 0.35)))

    def front(self, cv):
        u = np.array([math.cos(self.arm), math.sin(self.arm)])
        w = np.array([-u[1], u[0]])
        cv.poly([w * 9, u * 262, -w * 9], (235, 240, 250), fill=True)
        cv.poly([w * 9, u * 262, u * 20], (165, 172, 190), fill=True)
        cv.circle((0, 0), 26, (60, 66, 80))
        cv.circle((0, 0), 15, (255, 70, 90))
        Sim_front = super().front
        Sim_front(cv)

    def counter(self):
        return f"Popped: {self.popped:,}\n*{len(self.P):,}*\nballoons"

    def thumb_words(self):
        return "2 BALLOONS", f"{len(self.P):,} BALLOONS"

    def head(self, n):
        return f"1 Needle vs {n + self.popped:,} Balloons"


# ====================================================================== 10. merging gems
class Merge(Fill):
    key = "merge"
    weight = 1.2
    emoji = "💎"
    shapes = ("circle", "jar", "pot", "box")
    unit = "GEMS"
    thumb_start = 0.7
    glow_gain = 0.18
    SIZE = [11, 15, 20, 26, 33, 42, 53, 68, 88]

    def build(self):
        r = self.rng
        self.gcol = [tuple(int(c) for c in self.pal[k % len(self.pal)]) for k in range(9)]
        self.P.g[:] = (0, 900)
        self.P.e, self.P.calm = 0.25, 1.2
        self.V.e = 0.3
        self.acc, self.merges, self.best = 0.0, 0, 0
        self.max_t = float(r.uniform(31, 36))
        self.spins = r.uniform(-1, 1, 4000)
        self.hook = str(r.choice(["Same gems *MERGE* into a bigger one\nCan we make the *RAINBOW* circle?",
                                  "Two alike become *ONE* bigger gem\nuntil it is *FULL*"]))

    def update(self, dt):
        P, r = self.P, self.rng
        P.step(dt)
        if not self.live:
            return
        self.acc += dt * (16 + 45 * min(1, self.t / 12) + 110 * min(1.0, max(0, self.t - 13) / 5))
        wd = 180 if self.shape in ("circle", "jar") else 330
        while self.acc > 1:
            self.acc -= 1
            lv = int(r.choice([0, 0, 1, 1, 2]))
            P.add([r.uniform(-wd, wd), -340 + r.uniform(0, 30)], [r.normal(0, 60), 200], self.SIZE[lv], self.gcol[lv], lv, 0.12)
        pr = P.pairs
        if len(pr):
            i, j = pr[:, 0], pr[:, 1]
            ok = (P.tag[i] == P.tag[j]) & (P.cool[i] <= 0) & (P.cool[j] <= 0) & (P.tag[i] < 8)
            used, dead = set(), []
            for a, b in zip(i[ok], j[ok]):
                if a in used or b in used:
                    continue
                used.update((a, b))
                lv = int(P.tag[a]) + 1
                P.x[a] = (P.x[a] + P.x[b]) / 2
                P.v[a] = (P.v[a] + P.v[b]) / 2 + [0, -90]
                P.tag[a], P.r[a], P.col[a], P.cool[a] = lv, self.SIZE[lv] * 0.8, self.gcol[lv], 0.16
                dead.append(b)
                self.merges += 1
                self.best = max(self.best, lv)
                if lv >= 3:
                    self.fx.burst(P.x[a], self.gcol[lv], n=10, speed=240, r=3.4, life=0.45, rng=r, spread=self.SIZE[lv] * 0.5)
                if lv >= 2:
                    self.note(float(P.x[a, 0]), 0.35 + 0.07 * lv, self.trk.mel.level(lv / 8))
            if dead:
                m = np.ones(len(P), bool)
                m[dead] = False
                P.keep(m)
        want = np.array(self.SIZE, float)[P.tag]
        P.r += (want - P.r) * min(1.0, 8 * dt)
        self._chk -= dt
        if self._chk <= 0:
            self._chk = 0.2
            self.fullness = self.V.full(P.x, P.r)
            if self.fullness > 0.95 and self.t > 14:
                self.finish(f"*{self.merges:,}* MERGES!")

    def timeout(self):
        self.finish(f"*{self.merges:,}* MERGES!")

    def balls(self, cv):
        for k in range(len(self.P)):
            lv = int(self.P.tag[k])
            x = self.P.x[k]
            cv.sprite(props.get("gem", self.P.r[k] * 2.12 * cv.L.s, self.gcol[lv], 12 if lv == 8 else lv + 3), x,
                      float(x[0] / max(12, self.P.r[k])))

    def counter(self):
        return f"Merges\n*{self.merges:,}*"

    def thumb_words(self):
        return "1 MERGE", f"{self.merges:,} MERGES"

    def info(self):
        self.headline = f"{self.merges:,} Gems Merge Into One"
        d = super().info()
        d["thumb"] = f"{self.merges:,} MERGES"
        return d


# ====================================================================== 11. cells
class Cells(Fill):
    key = "cells"
    weight = 1.1
    emoji = "🦠"
    shapes = ("circle", "octagon", "heart")
    unit = "CELLS"
    glow_gain = 0.2
    thumb_start = 1.0

    def build(self):
        r = self.rng
        a, b = max((r.permutation(len(self.pal))[:2] for _ in range(6)), key=lambda q: np.abs(self.pal[q[0]].astype(int) - self.pal[q[1]]).sum())
        self.c2 = [tuple(int(c) for c in self.pal[a]), tuple(int(c) for c in self.pal[b])]
        self.P.g[:] = 0
        self.P.calm, self.P.e = 6.0, 0.1
        self.V.e = 0.1
        self.big = 8
        self.rb = 11.5
        self.speed = [1.0, float(r.uniform(1.75, 2.1))]
        ang = np.arange(self.big) * 2 * math.pi / self.big
        self.c0 = np.array({"heart": (0, -30)}.get(self.shape, (0, 0)), float)
        self.P.add(self.c0 + np.stack([np.cos(ang), np.sin(ang)], 1) * 48, [0, 0], 14, self.c2[0], 0)
        self.P.add([self.c0], [0, 0], 14, self.c2[1], 1)
        self.age = r.uniform(0, 1, len(self.P))
        self.rate = math.log2(self.V.area * 0.9 / (math.pi * 11.5 ** 2) / 9) / self.T / 0.82
        names = {(255, 214, 10): "Yellow", (255, 235, 40): "Yellow"}
        self.hook = str(r.choice([f"It splits *2x FASTER*\nCan 1 cell beat {self.big}?", f"1 fast cell vs {self.big} slow cells\nWho *FILLS* the dish?"]))

    def update(self, dt):
        P, r = self.P, self.rng
        P.v += (self.c0 - P.x) * (2.2 if self.fullness < 0.8 else 0.0) * dt
        P.v *= 1 - 3 * dt
        P.step(dt)
        if not self.live:
            return
        self.age += dt * self.rate * np.where(P.tag == 1, self.speed[1], self.speed[0]) * 0.72
        P.r = self.rb * (0.92 + 0.22 * np.clip(self.age, 0, 1))
        m = np.nonzero(self.age >= 1)[0]
        if len(m) and len(P) < 1500:
            m = m[:24]
            a = r.uniform(0, 6.28, len(m))
            d = np.stack([np.cos(a), np.sin(a)], 1) * self.rb * 0.6
            P.add(P.x[m] + d, P.v[m] + d * 3, P.r[m], P.col[m], P.tag[m])
            P.x[m] -= d
            self.age[m] = r.uniform(-0.12, 0.12, len(m))
            self.age = np.concatenate([self.age, r.uniform(-0.12, 0.12, len(m))])
            self.note(float(P.x[m[0], 0]), 0.5, self.trk.mel.level(min(1, len(P) / 900)))
        self._chk -= dt
        if self._chk <= 0:
            self._chk = 0.2
            self.fullness = self.V.full(P.x, P.r)
            if self.fullness > 0.97:
                self.done()

    def done(self):
        n = [int((self.P.tag == k).sum()) for k in (0, 1)]
        w = int(n[1] > n[0])
        self.finish("{#%02x%02x%02x}" % self.c2[w] + f"{'THE FAST CELL' if w else 'THE SLOW CELLS'}" + "{} WIN" + ("S!" if w else "!"))

    def timeout(self):
        self.done()

    def balls(self, cv):
        P = self.P
        dark = np.array([[int(c * 0.45) for c in q] for q in self.c2], np.uint8)[P.tag]
        cv.circles(P.x, P.r * 1.03, P.col, shine=False)
        cv.circles(P.x, P.r * 0.8, dark, shine=False)
        ang = P.x[:, 0] * 0.03 + P.x[:, 1] * 0.02
        cv.circles(P.x + np.stack([np.cos(ang), np.sin(ang)], 1) * P.r[:, None] * 0.15, P.r * 0.4, P.col, shine=False)

    def counter(self):
        n = [int((self.P.tag == k).sum()) for k in (0, 1)]
        return "{#%02x%02x%02x}" % self.c2[1] + f"{n[1]:,}" + "{}\nvs\n" + "{#%02x%02x%02x}" % self.c2[0] + f"{n[0]:,}" + "{}"

    def thumb_words(self):
        return "9 CELLS", f"{len(self.P):,} CELLS"

    def head(self, n):
        return f"1 Fast Cell vs {self.big} ({n:,} Cells)"


# ====================================================================== 12. popcorn
class Popcorn(Fill):
    key = "popcorn"
    weight = 1.2
    emoji = "🍿"
    shapes = ("pot", "jar", "box")
    unit = "POPS"
    thumb_start = 0.95
    glow_gain = 0.08
    T = (21, 26)

    def build(self):
        r = self.rng
        self.big = float(r.uniform(19, 23))
        self.N = int(self.V.area * 0.90 / (math.pi * self.big ** 2))
        n = self.N
        x = np.stack([r.uniform(-260, 260, n), r.uniform(120, 360, n)], 1)
        self.P.add(x, [0, 0], 7.5, (235, 150, 30), 0)
        self.P.g[1] = 800
        self.P.e, self.P.calm = 0.35, 1.5
        self.size = np.full(n, 7.5)
        self.popn = 0
        self.order = r.permutation(n)
        self.look = r.integers(0, 6, n)
        self.hook = str(r.choice([f"*{n}* kernels in one {NICE.get(self.shape, self.shape)}\nWill they all *FIT*?",
                                  "Every *POP* makes more heat\nHow full can it *GET*?"]))
        for _ in range(60):
            self.P.step(1 / 120)

    def update(self, dt):
        P, r = self.P, self.rng
        P.g[1] = 800 * (1 - 0.9 * self.popn / self.N)
        P.step(dt)
        if not self.live:
            return
        want = int(self.N * (math.exp(4.2 * min(1.0, max(0, self.t - 0.7) / self.T)) - 1) / (math.exp(4.2) - 1) + (self.t > 0.7))
        while self.popn < min(want, self.N):
            k = self.order[self.popn]
            self.popn += 1
            P.tag[k] = 1
            self.size[k] = self.big * r.uniform(0.88, 1.1)
            P.v[k] += [r.normal(0, 160), -r.uniform(500, 800)]
            self.sound("pop", float(P.x[k, 0]), 0.55)
            if self.popn % 4 == 0:
                self.note(float(P.x[k, 0]), 0.5, self.trk.mel.level(self.popn / self.N))
            self.fx.burst(P.x[k], (255, 240, 200), n=5, speed=260, r=2.6, life=0.35, rng=r)
        P.r += (self.size - P.r) * min(1.0, 14 * dt)
        self.fullness = self.popn / self.N
        if self.popn >= self.N:
            self.size *= 1 + 0.03 * dt
        if self.popn >= self.N and self.t > self.T + 1 and self.V.full(P.x, P.r) > 0.97:
            self.finish(f"*{self.N:,}* POPS - FULL!")

    def back(self, cv):
        super().back(cv)
        k = 0.6 + 0.4 * math.sin(self.t * 9)
        cv.circles(np.stack([np.linspace(-250, 250, 9), np.full(9, 378.0)], 1), np.full(9, 20 + 6 * k),
                   np.tile(np.array([[190, 50 + int(40 * k), 10]], np.uint8), (9, 1)), shine=False)

    def balls(self, cv):
        P = self.P
        raw = np.nonzero(P.tag == 0)[0]
        cv.circles(P.x[raw], P.r[raw], P.col[raw])
        for k in np.nonzero(P.tag == 1)[0]:
            cv.sprite(props.get("popcorn", P.r[k] * 2.5 * cv.L.s, int(self.look[k])), P.x[k], float(P.x[k, 0] * 0.03 + k))

    def counter(self):
        return f"Popped\n*{self.popn:,}*\nof {self.N:,}"

    def thumb_words(self):
        return "1 POP", f"{self.popn:,} POPS"

    def head(self, n):
        return f"{self.N:,} Popcorn Kernels Pop"


# ====================================================================== 13. rubber bands on a melon
class Bands(Fill):
    key = "bands"
    weight = 1.4
    emoji = "🍉"
    shapes = ("box",)
    unit = "BANDS"
    glow_gain = 0.15
    thumb_start = 1.0

    def build(self):
        r = self.rng
        self.N = int(r.integers(420, 640))
        self.T = float(r.uniform(19, 23))
        self.max_t = self.T + 9
        self.n = 1
        self.boom = None
        self.off = r.normal(0, 1, self.N)
        self.skin = [((28, 92, 40), (12, 48, 22)), ((36, 120, 48), (16, 62, 28)), ((196, 190, 50), (110, 130, 30))][int(r.integers(3))]
        self.flesh = [(255, 60, 80), (255, 60, 80), (255, 190, 40)][int(r.integers(3))]
        self.hook = str(r.choice(["How many *BANDS* until it *EXPLODES*?", "Every band squeezes it *TIGHTER*\nWhen does it *BURST*?"]))
        self.P.g[1] = 420
        self.P.calm = 0.8

    def squeeze(self):
        return 0.62 * (self.n / self.N) ** 0.62

    def half(self, y):
        """half width of the melon at height y"""
        s = self.squeeze()
        w = 318 * np.sqrt(np.clip(1 - (y / 372.0) ** 2, 0, 1))
        return w * (1 - s * np.exp(-(y / (62 + 40 * s)) ** 2)) * (1 + 0.10 * s * (np.abs(y) > 60))

    def update(self, dt):
        P, r = self.P, self.rng
        if self.boom is None:
            u = min(1.0, self.t / self.T)
            n = max(1, min(self.N, int(round(self.N * (math.exp(3.6 * u) - 1) / (math.exp(3.6) - 1))) + int(self.t * 1.6) + 1))
            if n > self.n:
                if self.n < 60 or self.n // 6 != n // 6:
                    self.note(self.rng.uniform(-200, 200), 0.6, self.trk.mel.level(n / self.N))
                self.n = n
            if self.n >= self.N:
                self.burst()
            return
        P.step(dt)
        self.age = self.t - self.boom
        self.spin += self.om * dt
        self.om *= 1 - 0.8 * dt
        if self.live and self.age > 1.5:
            self.finish(f"*{self.N}* BANDS!")

    def burst(self):
        P, r = self.P, self.rng
        self.boom, self.age = self.t, 0.0
        self.sound("boom", 0, 1.0)
        self.sound("shatter", 0, 0.8)
        n = self.N
        y = r.normal(0, 60, n)
        a = r.uniform(0, 6.28, n)
        s = r.uniform(200, 1100, n)
        P.add(np.stack([r.uniform(-120, 120, n), y], 1), np.stack([np.cos(a) * s, np.sin(a) * s - 250], 1), r.uniform(9, 17, n), self.paint(np.arange(n)), 0)
        m = int(self.V.area * 0.45 / (math.pi * 19 ** 2))
        yy = r.uniform(-340, 340, m)
        a = r.uniform(0, 6.28, m)
        s = r.uniform(150, 900, m)
        P.add(np.stack([r.uniform(-1, 1, m) * self.half(yy) * 0.9, yy], 1), np.stack([np.cos(a) * s, np.sin(a) * s - 200], 1), r.uniform(13, 25, m), self.flesh, 1)
        self.spin = r.uniform(0, 6.28, len(P))
        self.om = r.normal(0, 7, len(P))
        self.tilt = r.uniform(0.35, 1.0, len(P))
        self.shape_k = r.integers(0, 8, len(P))
        self.fx.burst(np.repeat(np.zeros((1, 2)), 260, 0) + r.normal(0, 120, (260, 2)), self.flesh, speed=1100, r=6, life=1.0, rng=r)

    def balls(self, cv):
        if self.boom is None:
            return self.melon(cv)
        P = self.P
        for k in np.nonzero(P.tag == 1)[0]:                     # chunks of melon
            a = self.spin[k] + np.linspace(0, 2 * math.pi, 7)[:-1]
            q = P.r[k] * 1.12 * (0.8 + 0.28 * np.sin(np.arange(6) * 2.3 + self.shape_k[k]))
            pts = P.x[k] + np.stack([np.cos(a) * q, np.sin(a) * q], 1)
            cv.poly(pts, self.flesh, fill=True)
            if self.shape_k[k] < 3:
                cv.poly(pts[:3], (210, 255, 190), 5, closed=False)
                cv.poly(pts[:3] * 1.0 + [1.5, 1.5], self.skin[0], 3, closed=False)
            else:
                cv.circle(P.x[k], 2.6, (30, 12, 14))
        for k in np.nonzero(P.tag == 0)[0]:
            cv.ellipse(P.x[k], P.r[k] * 1.05, P.r[k] * 1.05 * self.tilt[k], self.spin[k], tuple(int(c) for c in P.col[k]), 4.2)

    def melon(self, cv):
        y = np.linspace(-372, 372, 120)
        w = self.half(y)
        shake = math.sin(self.t * 70) * 4 * max(0.0, self.n / self.N - 0.6)
        out = np.vstack([np.stack([w + shake, y], 1), np.stack([-w + shake, y], 1)[::-1]])
        cv.poly(out, self.skin[0], fill=True)
        for k in range(-4, 5):                                  # wavy stripes follow the shape
            f, g = (k - 0.22) / 4.6, (k + 0.22) / 4.6
            wob = np.sin(y * 0.05 + k * 1.7) * 7
            b = np.vstack([np.stack([w * f + wob + shake, y], 1), np.stack([w * g + wob + shake, y], 1)[::-1]])
            cv.poly(b, self.skin[1], fill=True)
        hi = np.stack([w * -0.72 + shake, y], 1)[18:60]
        cv.poly(hi, tuple(min(255, int(c * 1.7)) for c in self.skin[0]), 10, closed=False)
        cv.poly(out, tuple(min(255, int(c * 1.25)) for c in self.skin[0]), 5)
        cv.rect(-12 + shake, -398, 12 + shake, -366, (112, 84, 42))
        n = self.n
        span = 12 + 95 * (n / self.N) ** 0.55
        yy = np.clip(self.off[:n] * 0.42, -1, 1) * span
        layer = np.arange(n) / self.N
        fat = 40 * layer ** 0.8 * np.exp(-(yy / (span * 0.8 + 1)) ** 2)
        hw = self.half(yy) + 3 + fat
        t = np.linspace(-1, 1, 9)
        for k in range(n):
            pts = np.stack([t * hw[k] + shake, yy[k] + 15 * (1 - t ** 2)], 1)
            c = self.pal[k % len(self.pal)]
            cv.poly(pts, tuple(int(v * 0.5) for v in c), 8.5, closed=False)
            cv.poly(pts, tuple(int(v) for v in c), 6, closed=False)

    def counter(self):
        return f"Bands\n*{self.n:,}*"

    def thumb_ready(self):
        return self.boom is not None and self.age > 0.55

    def thumb_words(self):
        return f"{int(self.thumb_start * 1.6) + 2} BANDS", f"{self.N} BANDS"

    def info(self):
        self.headline = f"{self.N} Rubber Bands vs 1 Melon"
        d = super().info()
        d["thumb"] = f"{self.N} BANDS"
        return d


# ====================================================================== 14. the rolling polygon
class Wheel(Sim):
    key = "wheel"
    weight = 1.0
    emoji = "🪵"
    glow_gain = 0.0
    wide = True                                                 # paints the whole picture (landscape)
    thumb_start = 0.8
    GROUND = 268.0

    def setup(self):
        r = self.rng
        self.sides = int(r.choice([3, 3, 4]))
        self.n0 = self.sides
        self.goal = int(r.choice([120, 180, 360]))
        self.R = float(r.uniform(215, 240))
        self.th, self.om, self.dist = 0.0, 1.6, 0.0
        self.T = float(r.uniform(15, 19))
        self.max_t = 44
        self.sky = [((46, 26, 88), (255, 128, 70)), ((12, 34, 84), (120, 205, 235)), ((70, 20, 60), (255, 170, 90)),
                    ((8, 14, 44), (84, 70, 150))][int(r.integers(4))]
        self.wood = [(214, 160, 92), (190, 120, 70), (232, 190, 120)][int(r.integers(3))]
        self.hills = [(float(r.uniform(0, 6)), float(r.uniform(0.004, 0.008)), float(r.uniform(22, 46))) for _ in range(3)]
        self.hook = str(r.choice([f"Every bump adds *MORE* sides\nCan a {'triangle' if self.n0 == 3 else 'square'} become a *WHEEL*?",
                                  f"{self.n0} sides to *{self.goal}* sides\nWhen does it roll *SMOOTH*?"]))
        self.headline = f"From {self.n0} Sides To {self.goal}"
        self.thumb = f"{self.goal} SIDES"
        self.cy = 0.0
        self.chips = 0

    def update(self, dt):
        n = self.sides
        st = 2 * math.pi / n
        ph = (self.th % st) - st / 2
        smooth = 1 - 3 / n
        acc = 5.2 * math.sin(-ph) * -1 * min(1.0, 8.0 / n) + (1.1 + 1.6 * smooth if self.live else -0.5)
        self.om = float(np.clip(self.om + acc * dt, 1.25, 5.5 if self.live else 4.0))
        old = int(self.th // st)
        self.th += self.om * dt
        r_in = self.R * math.cos(math.pi / n)
        self.cy = self.GROUND - self.R * math.cos(ph)
        self.dist += self.om * (self.R + r_in) / 2 * dt
        if self.live and int(self.th // st) != old:             # a face slaps the ground
            frac = (self.th % st) / st
            plan = self.n0 * (self.goal / self.n0) ** min(1.0, self.t / self.T)
            self.sides = min(self.goal, max(n, int(plan), n + 1 if n < plan + 2 else n))
            self.th = frac * 2 * math.pi / self.sides
            new = self.sides > n
            if new:
                self.note(0, 0.8, self.trk.mel.level(math.log(self.sides / 3) / math.log(self.goal / 3)))
            if n < 40:
                self.sound("crush", 0, 0.3)
            if new:
                self.fx.burst(np.repeat([[self.R * 0.35, self.GROUND - 8.0]], 10 if n < 30 else 4, 0), self.wood, speed=330, r=6, life=0.8, rng=self.rng)
            if self.sides >= self.goal:
                self.finish(f"*{self.goal}* SIDES - A WHEEL!")
                self.hold = 3.6

    def timeout(self):
        self.finish(f"*{self.sides}* SIDES!")

    def draw(self, cv):
        L = cv.L
        hw, hh = L.W / 2 / L.s + 20, L.H / 2 / L.s + 60
        cv.sky(*self.sky)
        x = np.linspace(-hw, hw, 70)
        cv.circle((hw * 0.42, -40), 62, (255, 236, 190))
        for k, (p, f, a) in enumerate(self.hills):
            y = 150 + k * 42 - a * np.sin(x * f + p + self.dist * f * (0.12 + 0.16 * k)) - a * 0.5 * np.sin(x * f * 2.3 + p * 2 + self.dist * f * 2.3 * (0.12 + 0.16 * k))
            c = tuple(int(u * (0.62 - 0.17 * k)) for u in self.sky[0])
            cv.poly(np.vstack([np.stack([x, y], 1), [(hw, hh), (-hw, hh)]]), tuple(max(6, v) for v in c), fill=True)
        g = self.GROUND
        cv.poly([(-hw, g), (hw, g), (hw, hh), (-hw, hh)], (44, 30, 24), fill=True)
        w = 92.0
        x0 = -hw - (self.dist % w)
        k = int(self.dist // w)
        while x0 < hw:
            q = 0.86 + 0.14 * math.sin(k * 2.4)
            cv.poly([(x0 + 2, g), (x0 + w - 2, g), (x0 + w - 2, g + 30), (x0 + 2, g + 30)], tuple(int(c * 0.62 * q) for c in self.wood), fill=True)
            cv.line((x0 + 2, g + 3), (x0 + w - 2, g + 3), tuple(int(c * 0.85 * q) for c in self.wood), 5)
            x0 += w
            k += 1
        n, c = self.sides, np.array([0.0, self.cy])
        st = 2 * math.pi / n
        a = np.arange(n) * st + math.pi / 2 + (self.th % st) - st + self.roll()
        U = np.stack([np.cos(a), np.sin(a)], 1)
        cv.poly(c + U * (self.R + 2), tuple(int(v * 0.35) for v in self.wood), fill=True)
        for k, f in enumerate(np.linspace(0.94, 0.12, 12)):
            cv.poly(c + U * self.R * f, tuple(int(v * (1.0 if k % 2 == 0 else 0.84)) for v in self.wood), fill=True)
        for k in range(4):                                      # cracks show that it turns
            q = self.spin_angle() + k * 1.7
            d = np.array([math.cos(q), math.sin(q)])
            q = self.R * math.cos(math.pi / n)
            cv.line(c + d * q * 0.45, c + d * q * (0.7 + 0.06 * k), tuple(int(v * 0.5) for v in self.wood), 4)
        cv.label(str(n), c, 92 if n < 100 else 78)

    def roll(self):
        return 0.0

    def spin_angle(self):
        return self.dist / self.R

    def counter(self):
        return f"Sides\n*{self.sides}*"

    def thumb_words(self):
        return f"{self.n0} SIDES", f"{self.sides} SIDES"


FILLERS = (SawFill, Bumpers, Laser, Crusher, Flip, Pins, Paint, Gears, Balloons, Merge, Cells, Popcorn, Bands, Wheel)
