"""The machines of the invented simulations. Each one touches objects in its own way and reports which ones it hit.

update(dt, hits) -> indices of objects that were hit now;  draw(cv);  aim() -> where objects should drift to when the
story is too slow (None = it reaches everywhere);  cover() -> [(x, y, r)] space the machine takes in the container.
zone: two machines with the same zone are never combined.
"""
import math

import numpy as np

import props
from pile import Bar, Disc

NONE = np.zeros(0, int)
STEEL, DARK = (176, 184, 200), (52, 56, 70)


class Rotor:
    """k arms around a centre"""

    def __init__(self, c, L, k, th, omega, kick=0.0):
        self.c, self.L, self.k, self.th, self.omega, self.kick, self.angle = np.array(c, float), L, k, th, omega, kick, 0.0
        self.vel = np.zeros(2)

    def update(self, dt):
        self.angle += self.omega * dt

    def arms(self):
        a = self.angle + np.arange(self.k) * 2 * math.pi / self.k
        return np.stack([np.cos(a), np.sin(a)], 1)

    def touch(self, x, r):
        d, U = x - self.c, self.arms()
        t = np.clip(d @ U.T, 0, self.L)
        e = d[:, None, :] - t[..., None] * U[None]
        q = np.hypot(e[..., 0], e[..., 1])
        j = q.argmin(1)
        i = np.arange(len(x))
        q, e = q[i, j], e[i, j]
        m = np.nonzero(q < r + self.th / 2)[0]
        n = e[m] / (q[m, None] + 1e-6)
        wv = np.stack([-d[m, 1], d[m, 0]], 1) * self.omega * 0.7
        return m, n, r[m] + self.th / 2 - q[m], wv


class Block:
    """moving rounded box"""

    def __init__(self, c, hw, hh, kick=0.0):
        self.c, self.hw, self.hh, self.kick, self.vel = np.array(c, float), hw, hh, kick, np.zeros(2)

    def update(self, dt):
        self.c = self.c + self.vel * dt

    def touch(self, x, r):
        d = x - self.c
        ax, ay = np.abs(d[:, 0]) - self.hw, np.abs(d[:, 1]) - self.hh
        out = np.hypot(np.maximum(ax, 0), np.maximum(ay, 0))
        ins = np.maximum(ax, ay)
        q = np.where(ins > 0, out, ins)
        m = np.nonzero(q < r)[0]
        sx, sy = np.sign(d[m, 0]), np.sign(d[m, 1])
        n = np.where((ins[m] > 0)[:, None], np.stack([np.maximum(ax[m], 0) * sx, np.maximum(ay[m], 0) * sy], 1),
                     np.where((ax[m] > ay[m])[:, None], np.stack([sx, 0 * sx], 1), np.stack([0 * sy, sy], 1)))
        n = n / (np.linalg.norm(n, axis=1)[:, None] + 1e-6)
        return m, n, r[m] - q[m], np.broadcast_to(self.vel, (len(m), 2))


class Machine:
    zone, name, when, noise, gravity = "all", "", "", "pop", None       # gravity: None = any, 0 = needs weightless, 1 = needs weight
    floor = wide = False                                          # floor / wide: needs a flat floor / a wide container

    def __init__(self, sim, col):
        self.s, self.col, self.rng = sim, tuple(int(c) for c in col), sim.rng
        self.c, self.R = sim.c0, sim.R0                          # middle of the container and radius of the space around it
        self.k = self.R / 385.0
        self.bodies, self.glow = [], 0.0
        self.make()
        sim.P.bodies += self.bodies

    def make(self):
        pass

    def aim(self):
        return None

    def cover(self):
        return []

    def hit_bodies(self, hits):
        o = [m for b, m, imp in hits if any(b is q for q in self.bodies)]
        return np.concatenate(o) if o else NONE

    def update(self, dt, hits):
        return self.hit_bodies(hits)


class Saw(Machine):
    zone, name, when, noise, floor, gravity = "floor", "SAW", "Every *SAW* hit", "crush", True, 1

    def make(self):
        self.r = 78 * self.k
        s = self.s
        y = np.arange(0, 440, 3.0)
        col = np.stack([np.full(len(y), self.c[0]), y], 1)
        self.y = float(y[s.V.at(col)[0] > 2].max()) - self.r - 7
        x = np.arange(-420, 420, 4.0)
        ok = x[s.V.at(np.stack([x, np.full(len(x), self.y)], 1))[0] > self.r * 0.5]
        self.x0, self.x1 = float(ok.min()), float(ok.max())
        self.d = Disc((self.rng.uniform(self.x0, self.x1), self.y), self.r, omega=11.0 * self.rng.choice([-1, 1]), kick=380)
        self.d.vel[0] = 150
        self.bodies = [self.d]

    def update(self, dt, hits):
        if not self.x0 < self.d.c[0] < self.x1:
            self.d.vel[0] = math.copysign(150, (self.x0 + self.x1) / 2 - self.d.c[0])
        return self.hit_bodies(hits)

    def aim(self):
        return self.d.c

    def cover(self):
        return [(*self.d.c, self.r)]

    def draw(self, cv):
        cv.sprite(props.get("saw", 2 * (self.r + 5) * cv.L.s, self.col), self.d.c, self.d.angle)


class Windmill(Machine):
    zone, name, when, noise = "centre", "WINDMILL", "Every *WINDMILL* hit", "pop"

    def make(self):
        self.n = int(self.rng.integers(2, 6))
        self.b = Rotor(self.c, 225 * self.k, self.n, 24 * self.k, float(self.rng.choice([-1, 1]) * self.rng.uniform(1.6, 2.6)), kick=120)
        self.bodies = [self.b]

    def aim(self):
        return self.c + self.b.arms()[0] * self.b.L * 0.6

    def cover(self):
        return [(*(self.c + u * t), 13 * self.k) for u in self.b.arms() for t in np.arange(0, self.b.L, 16)]

    def draw(self, cv):
        for k, u in enumerate(self.b.arms()):
            w = np.array([-u[1], u[0]]) * self.b.th / 2
            e = self.c + u * self.b.L
            cv.poly([self.c - w, e - w * 1.5, e + w * 1.5, self.c + w], self.col if k % 2 == 0 else (245, 245, 250), fill=True)
            cv.poly([self.c - w, e - w * 1.5, e + w * 1.5, self.c + w], (20, 22, 30), 3)
        cv.circle(self.c, 30 * self.k, DARK)
        cv.circle(self.c, 18 * self.k, STEEL)


class Wreck(Machine):
    zone, name, when, noise = "centre", "WRECKING BALL", "Every *WRECKING BALL* hit", "crush"

    def make(self):
        self.r, self.w = 66 * self.k, float(self.rng.uniform(1.5, 2.0))
        s = self.s
        y = np.arange(-440, 0, 3.0)
        ok = s.V.at(np.stack([np.full(len(y), self.c[0]), y], 1))[0] > 2
        self.top = np.array([self.c[0], float(y[ok].min())])
        self.L = float(self.c[1] - self.top[1]) + 70 * self.k
        self.amp = 0.82                                               # the widest swing that stays inside the walls
        while self.amp > 0.2:
            q = np.linspace(-self.amp, self.amp, 41)
            if s.V.at(self.top + self.L * np.stack([np.sin(q), np.cos(q)], 1))[0].min() > self.r + 4:
                break
            self.amp -= 0.02
        self.d = Disc(self.c, self.r, kick=90)
        self.bodies = [self.d]

    def at(self, t):
        a = self.amp * math.sin(self.w * t)
        return self.top + self.L * np.array([math.sin(a), math.cos(a)])

    def update(self, dt, hits):
        p = self.at(self.s.t)
        self.d.vel = (self.at(self.s.t + dt) - p) / dt
        self.d.c = p
        return self.hit_bodies(hits)

    def aim(self):
        return self.d.c

    def cover(self):
        return [(*self.d.c, self.r)]

    def draw(self, cv):
        n = int(self.L / 22)
        for k in range(n):
            cv.circle(self.top + (self.d.c - self.top) * (k + 0.5) / n, 9, (150, 154, 168), 5)
        cv.circle(self.d.c, self.r, (30, 32, 42))
        cv.circle(self.d.c, self.r * 0.93, (86, 90, 108))
        cv.circle(self.d.c - np.array([0.3, 0.34]) * self.r, self.r * 0.3, (170, 176, 194))
        cv.circle(self.d.c, self.r * 0.96, self.col, 6)


def cross(x, c, a0, a1):
    """objects a rotating line through c passes while turning from a0 to a1"""
    d = x - c
    s0 = -math.sin(a0) * d[:, 0] + math.cos(a0) * d[:, 1]
    s1 = -math.sin(a1) * d[:, 0] + math.cos(a1) * d[:, 1]
    return np.nonzero((s0 > 0) != (s1 > 0))[0]


def inside_line(s, p, u):
    t = np.arange(0, 900, 4.0)
    e = []
    for sg in (-1, 1):
        d = s.V.at(p + sg * u * t[:, None])[0]
        j = int(np.argmax(d < 3)) if (d < 3).any() else len(t) - 1
        e.append(p + sg * u * t[j])
    return e


def beam(cv, a, b, col, w=7):
    cv.line(a, b, tuple(int(c * 0.45) for c in col), w * 1.9)
    cv.line(a, b, col, w)
    cv.line(a, b, (255, 255, 255), w * 0.36)


class Laser(Machine):
    zone, name, when, noise = "line", "LASER", "Every *LASER* cut", "zap"

    def make(self):
        self.a, self.w = self.rng.uniform(0, 3), float(self.rng.choice([-1, 1]) * self.rng.uniform(1.2, 1.8))

    def update(self, dt, hits):
        a0, self.a = self.a, self.a + self.w * dt
        return cross(self.s.P.x, self.c, a0, self.a)

    def draw(self, cv):
        beam(cv, *inside_line(self.s, self.c, np.array([math.cos(self.a), math.sin(self.a)])), self.col)
        cv.circle(self.c, 22 * self.k, DARK)
        cv.circle(self.c, 10 * self.k, self.col)


class Scanner(Machine):
    zone, name, when, noise = "line", "SCANNER", "Every *SCAN*", "zap"

    def make(self):
        self.w = float(self.rng.uniform(1.3, 1.8))
        self.y = self.at(0)
        self.vert = self.rng.random() < 0.4

    def at(self, t):
        return float(-392 * math.cos(self.w * t))

    def update(self, dt, hits):
        y0, self.y = self.y, self.at(self.s.t)
        q = self.s.P.x[:, 0 if self.vert else 1]
        return np.nonzero((q > y0) != (q > self.y))[0]

    def draw(self, cv):
        p, u = (np.array([self.y, self.c[1]]), np.array([0., 1.])) if self.vert else (np.array([self.c[0], self.y]), np.array([1., 0.]))
        if self.s.V.at(p[None])[0][0] > 4:
            a, b = inside_line(self.s, p, u)
            beam(cv, a, b, self.col, 8)
            for q in (a, b):
                cv.circle(q, 14, DARK)
                cv.circle(q, 8, self.col)


class Hole(Machine):
    zone, name, when, noise, gravity = "centre", "BLACK HOLE", "Every *BLACK HOLE* trip", "whoosh", 0

    def make(self):
        self.r, self.a = 50 * self.k, 0.0

    def update(self, dt, hits):
        P, f = self.s.P, max(0.0, 1 - 1.4 * self.s.fullness)
        self.a += 3 * dt
        d = self.c - P.x
        q = np.hypot(d[:, 0], d[:, 1]) + 1e-6
        u = d / q[:, None]
        free = P.cool <= 0
        pull = (free * f * 900)[:, None]
        P.v += (u * pull + np.stack([-u[:, 1], u[:, 0]], 1) * pull * 0.5) * dt
        m = np.nonzero((q < self.r + P.r * 0.3) & free)[0]
        if len(m):                                               # spat out again
            a = self.rng.uniform(0, 6.28, len(m))
            w = np.stack([np.cos(a), np.sin(a)], 1)
            P.x[m] = self.c + w * (self.r + P.r[m, None])
            P.v[m] = w * 620
        return m

    def aim(self):
        return self.c

    def cover(self):
        return [(*self.c, self.r)]

    def draw(self, cv):
        for i in range(4):
            a = self.a + i * math.pi / 2
            t = np.linspace(0, 1, 18)
            q = self.r * (1 + 1.5 * t)
            cv.poly(self.c + np.stack([q * np.cos(a - 2.4 * t), q * np.sin(a - 2.4 * t)], 1), tuple(int(v * 0.8) for v in self.col), 7, closed=False)
        cv.circle(self.c, self.r * 1.12, self.col)
        cv.circle(self.c, self.r, (0, 0, 0))


class Lightning(Machine):
    zone, name, when, noise = "sky", "LIGHTNING", "Every *LIGHTNING* strike", "zap"

    def make(self):
        self.next, self.path, self.age = 0.8, None, 9.0

    def update(self, dt, hits):
        self.age += dt
        if self.s.t < self.next:
            return NONE
        P, r = self.s.P, self.rng
        self.next = self.s.t + r.uniform(0.35, 0.6)
        tgt = P.x[int(r.integers(len(P)))] if len(P) else self.c
        y = np.linspace(-392, max(tgt[1], -300), 12)
        x = tgt[0] + np.cumsum(r.normal(0, 16, 12))[::-1] * np.linspace(1, 0, 12)
        self.path, self.age = np.stack([x, y], 1), 0.0
        self.path = self.path[self.s.V.at(self.path)[0] > 0]
        d = np.hypot(P.x[:, 0] - np.interp(P.x[:, 1], y, x), np.maximum(0, P.x[:, 1] - tgt[1]))
        m = np.nonzero(d < 30 + P.r)[0]
        P.v[m] += r.normal(0, 260, (len(m), 2))
        return m

    def draw(self, cv):
        if self.path is not None and self.age < 0.22 and len(self.path) > 1:
            k = 1 - self.age / 0.22
            for w, c in ((18, 0.45), (9, 1.0)):
                cv.poly(self.path, tuple(int(v * c * k) for v in self.col), w, closed=False)
            cv.poly(self.path, (int(255 * k),) * 3, 4, closed=False)


class Bomb(Machine):
    zone, name, when, noise = "boom", "BOMB", "Every *BOMB*", "boom"

    def make(self):
        self.place()

    def place(self):
        P, r = self.s.P, self.rng
        if len(P):
            self.p = P.x[int(r.integers(len(P)))].copy()
        else:
            self.p = self.c.copy()
        self.p = self.p + (self.c - self.p) * 0.12
        self.t0, self.fuse, self.age, self.old = self.s.t, r.uniform(0.75, 1.1), 9.0, getattr(self, "p_old", self.p)

    def update(self, dt, hits):
        self.age += dt
        P = self.s.P
        if len(P) and len(P) < 60:                                # few objects: the bomb rolls after the nearest one
            e = P.x[int(np.hypot(*(P.x - self.p).T).argmin())] - self.p
            self.p = self.p + e / (np.linalg.norm(e) + 1e-6) * min(520 * dt, max(0.0, np.linalg.norm(e) - 45))
        if self.s.t - self.t0 < self.fuse:
            return NONE
        d = P.x - self.p
        q = np.hypot(d[:, 0], d[:, 1]) + 1e-6
        m = np.nonzero(q < 125 * self.k + P.r)[0]
        P.v[m] += d[m] / q[m, None] * 520
        self.p_old = self.p.copy()
        self.s.fx.burst(np.repeat(self.p[None], 26, 0), self.col, speed=620, r=5, life=0.5, rng=self.rng)
        self.s.sound("boom", float(self.p[0]), 0.55)
        self.place()
        self.age = 0.0
        return m

    def draw(self, cv):
        if self.age < 0.3:
            k = self.age / 0.3
            cv.circle(self.p_old, 125 * self.k * (0.4 + 0.6 * k), tuple(int(v * (1 - k)) for v in self.col), 12)
        p, u = self.p, min(1.0, (self.s.t - self.t0) / self.fuse)
        r = 25 * (1 + 0.14 * math.sin(self.s.t * 30 * (0.5 + u)))
        cv.line(p + [8, -r], p + [20, -r - 16], (190, 160, 110), 6)
        cv.circle(p + [20, -r - 16], 7, (255, 220, 80) if int(self.s.t * 14) % 2 else (255, 110, 30))
        cv.circle(p, r, (18, 18, 26))
        cv.circle(p, r, self.col, 4)
        cv.circle(p - [r * .35, r * .35], r * 0.22, (200, 205, 220))


class Shock(Machine):
    zone, name, when, noise = "boom", "SHOCKWAVE", "Every *SHOCKWAVE*", "whoosh"

    def make(self):
        self.q, self.gap = 0.0, 0.0

    def update(self, dt, hits):
        P = self.s.P
        q0, self.q = self.q, self.q + 430 * dt
        if self.q > 640:
            self.q = 0.0
        d = P.x - self.c
        q = np.hypot(d[:, 0], d[:, 1]) + 1e-6
        m = np.nonzero((q >= q0) & (q < self.q))[0]
        P.v[m] += d[m] / q[m, None] * 130
        return m

    def draw(self, cv):
        a = np.linspace(0, 2 * math.pi, 120)
        for k, w in ((0, 9), (26, 5), (46, 3)):
            q = self.q - k
            if q > 4:
                p = self.c + np.stack([q * np.cos(a), q * np.sin(a)], 1)
                ok = self.s.V.at(p)[0] > 3
                f = 1 - k / 70
                for i in np.nonzero(ok[:-1] & ok[1:])[0]:
                    cv.line(p[i], p[i + 1], tuple(int(v * f) for v in self.col), w)
        cv.circle(self.c, 15 * self.k * (1 + 0.5 * max(0, 1 - self.q / 120)), self.col)


class Hammer(Machine):
    zone, name, when, noise, gravity = "sky", "HAMMER", "Every *HAMMER* slam", "crush", 1
    wide = True

    def make(self):
        s = self.s
        y = np.arange(-440, 0, 3.0)
        ok = s.V.at(np.stack([np.full(len(y), self.c[0]), y], 1))[0] > 2
        self.top = float(y[ok].min())
        self.hw, self.hh = 150 * self.k, 48 * self.k
        x = np.arange(0, 400, 4.0)
        d = s.V.at(np.stack([self.c[0] + x, np.full(len(x), self.top + self.hh * 2 + 20)], 1))[0]
        self.hw = min(self.hw, float(x[d > 8].max()) - 12 if (d > 8).any() else self.hw)
        self.y0 = self.top + self.hh + 14
        self.b = Block((self.c[0], self.y0), self.hw, self.hh)
        self.bodies = [self.b]
        self.down, self.wait = False, 0.6

    def update(self, dt, hits):
        b, P = self.b, self.s.P
        m = self.hit_bodies(hits)
        if self.down:
            b.vel[1] = min(1100, b.vel[1] + 3800 * dt)
            under = m[P.x[m, 1] > b.c[1]] if len(m) else m
            low = self.s.V.at(np.array([[self.c[0], b.c[1] + self.hh + 26]]))[0][0] < 4
            if low or len(under) > 6 or (len(under) and P.x[under, 1].max() + P.r[under].max() > 330):
                self.down, self.wait = False, 0.35
                b.vel[1] = -520
                self.s.sound("boom", 0, 0.4)
                d = np.abs(P.x[:, 0] - b.c[0]) < self.hw + P.r
                z = np.nonzero(d & (P.x[:, 1] > b.c[1]) & (P.x[:, 1] < b.c[1] + self.hh + 150))[0]
                P.v[z] += self.rng.normal(0, 190, (len(z), 2)) - [0, 160]
                return z
        else:
            if b.c[1] <= self.y0:
                b.c[1], b.vel[1] = self.y0, 0.0
                self.wait -= dt
                if self.wait <= 0:
                    self.down = True
        return NONE

    def aim(self):
        return np.array([self.c[0], 330.0])

    def cover(self):
        q = self.hh
        return [(self.b.c[0] + x, self.b.c[1], q * 1.05) for x in np.linspace(-self.hw + q * .6, self.hw - q * .6, 8)]

    def draw(self, cv):
        x, y = self.b.c
        cv.rect(x - 16, self.top, x + 16, y - self.hh, (96, 100, 116))
        cv.rect(x - self.hw, y - self.hh, x + self.hw, y + self.hh, tuple(int(v * 0.4) for v in self.col))
        cv.rect(x - self.hw + 7, y - self.hh + 7, x + self.hw - 7, y + self.hh - 20, self.col)
        for k in range(8):
            a, b = x - self.hw + 2 * self.hw * k / 8, x - self.hw + 2 * self.hw * (k + 1) / 8
            cv.rect(a, y + self.hh - 14, b, y + self.hh, (250, 205, 30) if k % 2 else (24, 24, 30))


class Bumpers(Machine):
    zone, name, when, noise, gravity = "ring", "BUMPER", "Every *BUMPER* hit", "pop", 0

    def make(self):
        self.n, self.D, self.L = int(self.rng.integers(3, 6)), 235 * self.k, 70 * self.k
        self.a, self.w = self.rng.uniform(0, 6), float(self.rng.choice([-.5, .5, .3]))
        self.round = self.rng.random() < 0.5
        self.f = np.zeros(self.n)
        self.bodies = [Disc((0, 0), 40 * self.k, kick=190) if self.round else Bar((0, 0), (1, 0), 22 * self.k, kick=190) for _ in range(self.n)]
        self.place(0)

    def place(self, dt):
        self.a += self.w * dt
        self.f *= max(0, 1 - 8 * dt)
        for i, b in enumerate(self.bodies):
            q = self.a + i * 2 * math.pi / self.n
            u = np.array([math.cos(q), math.sin(q)])
            w = np.array([-u[1], u[0]]) * self.L
            c = self.c + u * self.D
            if self.round:
                b.c = c
            else:
                b.a, b.b = c - w, c + w

    def update(self, dt, hits):
        self.place(dt)
        for b, m, imp in hits:
            for i, q in enumerate(self.bodies):
                if b is q and len(m):
                    self.f[i] = 1
        return self.hit_bodies(hits)

    def aim(self):
        b = self.bodies[int(self.s.t * 1.5) % self.n]
        return b.c if self.round else (b.a + b.b) / 2

    def cover(self):
        if self.round:
            return [(*b.c, b.R) for b in self.bodies]
        return [(*(b.a + (b.b - b.a) * t), 12 * self.k) for b in self.bodies for t in np.linspace(0, 1, 9)]

    def draw(self, cv):
        for b, f in zip(self.bodies, self.f):
            c = (255, 255, 255) if f > 0.4 else self.col
            if self.round:
                cv.circle(b.c, b.R * (1 + .12 * f), DARK)
                cv.circle(b.c, b.R * (0.88 + .12 * f), c)
                cv.circle(b.c, b.R * 0.52, (250, 250, 255) if f < .4 else self.col)
            else:
                cv.line(b.a, b.b, DARK, b.th + 9)
                cv.line(b.a, b.b, c, b.th)


class Wall(Machine):
    zone, name, when, noise = "wall", "WALL", "Every wall *BOUNCE*", "pop"

    def make(self):
        self.s.V.e = 0.95

    def update(self, dt, hits):
        o = [m for b, m, imp in hits if b is None]
        return o[0] if o else NONE

    def aim(self):
        a = self.s.t * 1.3
        return self.c + 360 * np.array([math.cos(a), math.sin(a)])

    def draw(self, cv):
        cv.poly(self.s.V.pts, self.col, 4 + 3 * math.sin(self.s.t * 6))


class FlipBox(Machine):
    zone, name, when, noise, gravity = "gravity", "GRAVITY FLIP", "Every *GRAVITY FLIP*", "whoosh", 1

    def make(self):
        self.next, self.d, self.age = 1.6, 0.0, 9.0
        self.turn = float(self.rng.choice([math.pi, math.pi / 2, math.pi * 2 / 3]))

    def update(self, dt, hits):
        s = self.s
        self.age += dt
        s.gdir = self.d
        if s.t < self.next:
            return NONE
        self.next = s.t + 1.5 - 0.5 * min(1, s.t / s.T)
        self.d += self.turn
        self.age = 0.0
        s.sound("whoosh", 0, 0.35)
        return np.arange(len(s.P))

    def draw(self, cv):
        k = max(0.0, 1 - self.age / 0.8)
        u = np.array([math.sin(self.d), math.cos(self.d)])
        w = np.array([-u[1], u[0]])
        col = tuple(int(v * (0.28 + 0.72 * k)) for v in self.col)
        for q in (-60, 0, 60):
            p = self.c + u * (q - 10)
            cv.poly([p - w * 46, p + u * 40, p + w * 46], col, 13, closed=False)


class Portal(Machine):
    zone, name, when, noise = "sides", "PORTAL", "Every *PORTAL* jump", "zap"

    def make(self):
        self.r, self.a = 52 * self.k, self.rng.uniform(0, 3)
        self.w = float(self.rng.choice([-0.5, 0.5]))
        self.c2 = tuple(255 - v for v in self.col)

    def ps(self):
        u = np.array([math.cos(self.a), math.sin(self.a)]) * 250 * self.k
        return self.c + u, self.c - u

    def update(self, dt, hits):
        P = self.s.P
        self.a += self.w * dt
        p, q = self.ps()
        o = []
        for a, b in ((p, q), (q, p)):
            m = np.nonzero((np.hypot(*(P.x - a).T) < self.r) & (P.cool <= 0))[0]
            if len(m):
                P.x[m] = b + (P.x[m] - a) * 0.8
                sp = np.linalg.norm(P.v[m], axis=1)[:, None] + 1
                P.v[m] *= np.maximum(1, 330 / sp)
                o.append(m)
        return np.concatenate(o) if o else NONE

    def aim(self):
        return self.ps()[int(self.s.t) % 2]

    def draw(self, cv):
        for p, c in zip(self.ps(), (self.col, self.c2)):
            cv.circle(p, self.r * 1.08, c)
            cv.circle(p, self.r * 0.86, tuple(int(v * 0.25) for v in c))
            for k in range(3):
                a = self.s.t * 5 + k * 2.1
                t = np.linspace(0, 1, 10)
                cv.poly(p + np.stack([self.r * .8 * t * np.cos(a + 3 * t), self.r * .8 * t * np.sin(a + 3 * t)], 1), c, 5, closed=False)


class Ufo(Machine):
    zone, name, when, noise = "sky", "UFO", "Every *UFO* beam", "zap"

    def make(self):
        self.ph = self.rng.uniform(0, 6)
        s = self.s
        self.y = self.c[1] - self.R * 0.78
        x = np.arange(0, 420, 4.0)
        d = s.V.at(np.stack([self.c[0] + x, np.full(len(x), self.y)], 1))[0]
        self.w = max(40.0, float(x[d > 40].max()) if (d > 40).any() else 40.0)
        self.p, self.tick, self.on = np.array([self.c[0], self.y]), 0.0, 0.0

    def update(self, dt, hits):
        P = self.s.P
        self.p = np.array([self.c[0] + self.w * math.sin(self.s.t * 1.1 + self.ph), self.y + 8 * math.sin(self.s.t * 4)])
        d = P.x - self.p
        ins = (d[:, 1] > 20) & (np.abs(d[:, 0]) < 34 + 0.16 * d[:, 1])
        P.v[ins] += np.stack([-d[ins, 0] * 5, np.full(ins.sum(), -900 * max(0, 1 - self.s.fullness))], 1) * dt
        self.tick -= dt
        if self.tick > 0:
            return NONE
        self.tick = 0.3
        return np.nonzero(ins)[0]

    def draw(self, cv):
        x, y = self.p
        a, b = inside_line(self.s, self.p + [0, 30], np.array([0., 1.]))
        e = max(b[1], a[1]) - y
        for f, c in ((1.0, 0.16), (0.62, 0.30)):
            cv.poly([(x - 30 * f, y + 14), (x + 30 * f, y + 14), (x + (34 + .16 * e) * f, y + e), (x - (34 + .16 * e) * f, y + e)], tuple(int(v * c) for v in self.col), fill=True)

    def draw_top(self, cv):
        x, y = self.p
        a = np.linspace(0, 2 * math.pi, 40)
        E = lambda cx, cy, rx, ry: np.stack([cx + rx * np.cos(a), cy + ry * np.sin(a)], 1)        # noqa: E731
        cv.poly(E(x, y - 14, 34, 30), (170, 230, 255), fill=True)
        cv.poly(E(x, y + 4, 74, 22), (70, 76, 96), fill=True)
        cv.poly(E(x, y, 74, 19), STEEL, fill=True)
        for k in range(5):
            cv.circle((x - 52 + k * 26, y + 3), 6.5, self.col if (k + int(self.s.t * 8)) % 2 else (255, 255, 255))


class Gears(Machine):
    zone, name, when, noise = "centre", "GEAR", "Every *GEAR* bite", "crush"

    def make(self):
        self.r = 82 * self.k
        w = float(self.rng.choice([-1, 1]) * 4.5)
        self.bodies = [Disc(self.c + [s * (self.r + 2), 0], self.r * 0.96, omega=s * w, kick=130) for s in (-1, 1)]

    def aim(self):
        return self.c + [0, -self.r * 0.5]

    def cover(self):
        return [(*b.c, b.R) for b in self.bodies]

    def draw(self, cv):
        for i, b in enumerate(self.bodies):
            cv.sprite(props.get("gear", 2.12 * self.r * cv.L.s, self.col if i else STEEL, 16, 1), b.c, b.angle + i * 0.2)


class Geyser(Machine):
    zone, name, when, noise, floor, gravity = "floor", "VOLCANO", "Every *VOLCANO* blast", "boom", True, 1

    def make(self):
        self.next, self.age = 1.0, 9.0
        y = np.arange(0, 440, 3.0)
        self.y = float(y[self.s.V.at(np.stack([np.full(len(y), self.c[0]), y], 1))[0] > 2].max())

    def update(self, dt, hits):
        self.age += dt
        s, P = self.s, self.s.P
        m = NONE
        if s.t > self.next:
            self.next, self.age = s.t + 1.35 - 0.5 * min(1, s.t / s.T), 0.0
            s.sound("boom", 0, 0.45)
            m = np.nonzero(np.abs(P.x[:, 0] - self.c[0]) < 74 * self.k + P.r)[0]
        if self.age < 0.25:
            z = np.abs(P.x[:, 0] - self.c[0]) < 70 * self.k
            P.v[z, 1] -= 6500 * dt * max(.15, 1 - s.fullness)
            P.v[z, 0] += self.rng.normal(0, 2600 * dt, int(z.sum())) * 4
            s.fx.burst(np.array([[self.c[0], self.y - 60]]).repeat(2, 0), self.col, speed=760, r=7, life=0.6, rng=self.rng)
        return m

    def aim(self):
        return np.array([self.c[0], self.y])

    def cover(self):
        return [(self.c[0], self.y - 8, 44 * self.k)]

    def draw(self, cv):
        x, y, k = self.c[0], self.y, self.k
        cv.poly([(x - 92 * k, y), (x - 34 * k, y - 70 * k), (x + 34 * k, y - 70 * k), (x + 92 * k, y)], (74, 46, 42), fill=True)
        g = 1.0 if self.age < 0.35 else 0.55 + 0.25 * math.sin(self.s.t * 8)
        cv.poly([(x - 34 * k, y - 70 * k), (x + 34 * k, y - 70 * k), (x + 20 * k, y - 48 * k), (x, y - 30 * k), (x - 16 * k, y - 50 * k)], tuple(int(v * g) for v in self.col), fill=True)


class Tornado(Machine):
    zone, name, when, noise = "sweep", "TORNADO", "Every *TORNADO* spin", "whoosh"

    def make(self):
        self.x, self.tick = float(self.c[0]), 0.0

    def update(self, dt, hits):
        P = self.s.P
        self.x = self.c[0] + self.R * 0.72 * math.sin(self.s.t * 0.9)
        d = P.x[:, 0] - self.x
        w = 46 + (330 - P.x[:, 1]) * 0.11
        ins = np.abs(d) < w
        f = max(0.1, 1 - self.s.fullness)
        P.v[ins, 0] += (-d[ins] * 60 + 2600 * np.sin(self.s.t * 16 + P.x[ins, 1] * 0.05)) * dt * f
        P.v[ins, 1] -= 1500 * dt * f
        self.tick -= dt
        if self.tick > 0:
            return NONE
        self.tick = 0.4
        return np.nonzero(ins)[0]

    def draw(self, cv):
        for i, y in enumerate(np.linspace(-360, 350, 17)):
            w = 46 + (330 - y) * 0.11
            x = self.x + 14 * math.sin(self.s.t * 9 + i * 0.7)
            if self.s.V.at(np.array([[x - w, y], [x + w, y]]))[0].min() > 2:
                f = 0.45 + 0.3 * math.sin(self.s.t * 16 + i)
                cv.ellipse((x, y), w, 10, 0.06 * math.sin(self.s.t * 7 + i), tuple(int(v * f) for v in self.col), 6)


class Monster(Machine):
    zone, name, when, noise = "roam", "MONSTER", "Every *MONSTER* bite", "crush"

    def make(self):
        self.r = 54 * self.k
        self.d = Disc(self.c + [0, 60 * self.k], self.r, kick=230)
        self.bodies = [self.d]
        self.u, self.bite, self.tgt, self.wait = np.array([1., 0.]), 0.0, None, 0.0

    def update(self, dt, hits):
        P = self.s.P
        self.bite = max(0.0, self.bite - 5 * dt)
        self.wait -= dt
        if self.wait <= 0 and len(P):
            self.wait = 0.55
            near = np.argsort(np.hypot(*(P.x - self.d.c).T))[: max(1, len(P) // 2)]
            self.tgt = P.x[self.rng.choice(near)].copy()
        if self.tgt is not None:
            g = self.tgt - self.d.c
            v = g / (np.linalg.norm(g) + 1e-6) * min(330, 5 * np.linalg.norm(g)) * max(0.45, 1 - 0.5 * self.s.fullness)
            self.d.vel += (v - self.d.vel) * min(1, 6 * dt)
        sd, n = self.s.V.at(self.d.c[None])
        if sd[0] < self.r + 6:
            self.d.c = self.d.c + n[0] / (np.linalg.norm(n[0]) + 1e-6) * (self.r + 6 - sd[0])
        if np.linalg.norm(self.d.vel) > 30:
            self.u = self.u + (self.d.vel / np.linalg.norm(self.d.vel) - self.u) * min(1, 8 * dt)
        m = self.hit_bodies(hits)
        if len(m):
            self.bite = 1.0
        return m

    def aim(self):
        return self.d.c

    def cover(self):
        return [(*self.d.c, self.r)]

    def draw(self, cv):
        c, r = self.d.c, self.r * 1.06
        a0 = math.atan2(self.u[1], self.u[0])
        g = 0.2 + 0.55 * (0.5 + 0.5 * math.sin(self.s.t * 13)) * (1 if self.bite > 0 else 0.7)
        a = np.linspace(a0 + g, a0 + 2 * math.pi - g, 50)
        body = np.vstack([c + r * np.stack([np.cos(a), np.sin(a)], 1), [c]])
        cv.poly(body, self.col, fill=True)
        cv.poly(body, (16, 16, 24), 5)
        for s in (-1, 1):                                        # teeth
            for t in (0.45, 0.72):
                e = np.array([math.cos(a0 + s * g), math.sin(a0 + s * g)])
                w = np.array([-e[1], e[0]]) * -s
                cv.poly([c + e * r * t, c + e * r * (t + .2), c + e * r * (t + .1) + w * r * .17], (255, 255, 255), fill=True)
        sg = -1 if self.u[0] >= 0 else 1
        e = c + r * 0.55 * np.array([math.cos(a0 + sg * 1.25), math.sin(a0 + sg * 1.25)])
        cv.circle(e, r * 0.24, (255, 255, 255))
        cv.circle(e + self.u * r * 0.07, r * 0.12, (14, 14, 20))


class Comet(Machine):
    zone, name, when, noise = "roam", "COMET", "Every *COMET* hit", "pop"

    def make(self):
        self.r = 38 * self.k
        self.d = Disc(self.c, self.r, omega=5, kick=240)
        a = self.rng.uniform(0, 6.28)
        self.d.vel = 430 * np.array([math.cos(a), math.sin(a)])
        self.bodies, self.tr = [self.d], []

    def update(self, dt, hits):
        d = self.d
        m, n, dep = self.s.V.touch(d.c[None], np.array([self.r + 4]))
        if len(m):
            d.c = d.c + n[0] * dep[0]
            vn = d.vel @ n[0]
            if vn < 0:
                d.vel = d.vel - 2 * vn * n[0]
                a = self.rng.normal(0, 0.35)
                d.vel = np.array([d.vel[0] * math.cos(a) - d.vel[1] * math.sin(a), d.vel[0] * math.sin(a) + d.vel[1] * math.cos(a)])
                if d.vel @ n[0] < 90:
                    d.vel = d.vel + n[0] * 160
        d.vel *= 430 * (1 - 0.45 * self.s.fullness) / (np.linalg.norm(d.vel) + 1e-6)
        self.tr = (self.tr + [d.c.copy()])[-36:]
        return self.hit_bodies(hits)

    def aim(self):
        return self.d.c

    def cover(self):
        return [(*self.d.c, self.r)]

    def draw(self, cv):
        for i, p in enumerate(self.tr[::3]):
            f = (i + 1) / 12
            cv.circle(p, self.r * (0.25 + 0.6 * f), tuple(int(v * 0.55 * f) for v in self.col))
        cv.circle(self.d.c, self.r, self.col)
        cv.circle(self.d.c, self.r * 0.68, (255, 244, 214))


class Snake(Machine):
    zone, name, when, noise = "roam", "SNAKE", "Every *SNAKE* bite", "pop"

    def make(self):
        self.r = 30 * self.k
        self.d = Disc(self.c, self.r, kick=170)
        self.bodies, self.tr, self.a = [self.d], [self.c.copy()] * 150, self.rng.uniform(0, 6)

    def update(self, dt, hits):
        d, P = self.d, self.s.P
        self.a += (1.9 * math.sin(self.s.t * 2.3) + 0.9 * math.sin(self.s.t * 0.7)) * dt
        sd, n = self.s.V.at(d.c[None])
        if sd[0] < self.r + 60:                                  # turn away from the wall
            b = math.atan2(n[0, 1], n[0, 0])
            self.a += ((b - self.a + math.pi) % (2 * math.pi) - math.pi) * min(1, 7 * dt)
        d.vel = 270 * np.array([math.cos(self.a), math.sin(self.a)])
        if sd[0] < self.r + 5:
            d.c = d.c + n[0] / (np.linalg.norm(n[0]) + 1e-6) * (self.r + 5 - sd[0])
        self.tr = [d.c.copy()] + self.tr[:149]
        return self.hit_bodies(hits)

    def aim(self):
        return self.d.c

    def cover(self):
        return [(*self.d.c, self.r)]

    def draw(self, cv):
        for i in range(140, 0, -5):
            cv.circle(self.tr[i], self.r * (0.95 - 0.0045 * i), (16, 18, 26))
            cv.circle(self.tr[i], self.r * (0.82 - 0.0045 * i), self.col if (i // 5) % 3 else (250, 250, 240))
        u = np.array([math.cos(self.a), math.sin(self.a)])
        w = np.array([-u[1], u[0]])
        cv.line(self.d.c + u * self.r, self.d.c + u * self.r * 1.6, (255, 50, 80), 5)
        cv.circle(self.d.c, self.r * 1.12, (16, 18, 26))
        cv.circle(self.d.c, self.r, self.col)
        for s in (-1, 1):
            e = self.d.c + u * self.r * 0.35 + w * s * self.r * 0.48
            cv.circle(e, self.r * 0.28, (255, 255, 255))
            cv.circle(e + u * 2, self.r * 0.15, (10, 10, 16))


class Crash(Machine):
    zone, name, when, noise = "wall", "CRASH", "Every *CRASH* between two", "pop"

    def update(self, dt, hits):
        P = self.s.P
        pr = P.pairs
        if not len(pr):
            return NONE
        pr = pr[(pr < len(P)).all(1)]
        v = np.linalg.norm(P.v[pr[:, 0]] - P.v[pr[:, 1]], axis=1)
        q = pr[v > 60]
        return q[:, 0]

    def aim(self):
        return self.c + 120 * np.array([math.cos(self.s.t), math.sin(self.s.t)])

    def draw(self, cv):
        pass


class Meteor(Machine):
    zone, name, when, noise = "boom", "METEOR", "Every *METEOR*", "boom"

    def make(self):
        self.m, self.next, self.u = [], 0.4, np.array([0.38, 0.92])

    def update(self, dt, hits):
        s, P, r = self.s, self.s.P, self.rng
        if s.t > self.next and len(P):
            self.next = s.t + r.uniform(0.28, 0.5)
            tgt = P.x[int(r.integers(len(P)))].copy()
            self.m.append([tgt - self.u * 900, tgt])
        o, keep = [], []
        for q in self.m:
            if len(P) and len(P) < 60:                            # few objects: meteors follow the nearest one
                e = P.x[int(np.hypot(*(P.x - q[1]).T).argmin())] - q[1]
                q[0], q[1] = q[0] + e, q[1] + e
            q[0] = q[0] + self.u * 1150 * dt
            if (q[1] - q[0]) @ self.u <= 0:
                d = P.x - q[1]
                z = np.hypot(d[:, 0], d[:, 1]) + 1e-6
                i = np.nonzero(z < 62 * self.k + P.r)[0]
                P.v[i] += d[i] / z[i, None] * 330
                o.append(i)
                s.fx.burst(np.repeat(q[1][None], 12, 0), self.col, speed=480, r=5, life=0.4, rng=r)
            else:
                keep.append(q)
        self.m = keep
        return np.concatenate(o) if o else NONE

    def draw(self, cv):
        for p, t in self.m:
            if p[1] > -470:
                for k in range(7, 0, -1):
                    cv.circle(p - self.u * k * 15, 21 - k * 2.4, tuple(int(v * (1 - k / 9)) for v in self.col))
                cv.circle(p, 21, (92, 70, 64))
                cv.circle(p, 21, self.col, 5)


MACHINES = {"saw": Saw, "windmill": Windmill, "wreck": Wreck, "laser": Laser, "scanner": Scanner, "hole": Hole, "lightning": Lightning,
            "bomb": Bomb, "shock": Shock, "hammer": Hammer, "bumpers": Bumpers, "wall": Wall, "flip": FlipBox, "portal": Portal,
            "ufo": Ufo, "gears": Gears, "geyser": Geyser, "tornado": Tornado, "monster": Monster, "comet": Comet, "snake": Snake,
            "crash": Crash, "meteor": Meteor}
# what the second machine does in the rule text ("... but the BLACK HOLE eats them")
EATERS = {"saw": "the *SAW* destroys them", "wreck": "the *WRECKING BALL* smashes them", "laser": "the *LASER* burns them",
          "hole": "the *BLACK HOLE* eats them", "lightning": "*LIGHTNING* zaps them", "bomb": "*BOMBS* blow them up",
          "hammer": "the *HAMMER* smashes them", "ufo": "the *UFO* steals them", "gears": "the *GEARS* grind them",
          "geyser": "the *VOLCANO* burns them", "tornado": "the *TORNADO* takes them", "monster": "the *MONSTER* eats them",
          "comet": "the *COMET* melts them", "snake": "the *SNAKE* eats them", "meteor": "*METEORS* hit them",
          "windmill": "the *WINDMILL* chops them", "scanner": "the *SCANNER* deletes them",
          "wall": "the *WALL* pops them", "shock": "the *SHOCKWAVE* breaks them", "portal": "the *PORTAL* swallows them",
          "bumpers": "the *BUMPERS* pop them"}
