"""Professional scenes on the shared style (style.py) and sound (notes.py). Upgraded so far: split, rings, turf.

A scene: one rule (max 10 words), one counter, starts with almost nothing, gets faster and fuller, ends at a climax.
"""
import math

import cv2
import numpy as np

import style
from engine import Fx
from notes import Notes
from pile import Pile
from style import ARENA, hsv, hsv_arr


# ---------------------------------------------------------------- exact arenas (no pixels: nothing can slip through)
class Circle:
    def __init__(self, R=ARENA, e=1.0):
        self.R, self.e, self.area, self.omega = R, e, math.pi * R * R, 0.0

    def update(self, dt):
        pass

    def pts(self):
        a = np.linspace(0, 2 * math.pi, 220, endpoint=False)
        return np.stack([np.cos(a), np.sin(a)], 1) * self.R

    def depth(self, x, r):
        """how far each ball reaches through the wall (negative = inside), and the direction back in"""
        q = np.hypot(x[:, 0], x[:, 1]) + 1e-9
        return q + r - self.R, -x / q[:, None]

    def touch(self, x, r):
        d, n = self.depth(x, r)
        m = np.nonzero(d > 0)[0]
        return m, n[m], d[m]


class Polygon(Circle):
    """regular polygon that may turn"""

    def __init__(self, sides=6, R=ARENA, omega=0.0, angle=0.0, e=1.0):
        self.k, self.R, self.omega, self.angle, self.e = sides, R, omega, angle, e
        self.ap = R * math.cos(math.pi / sides)
        self.area = 0.5 * sides * R * R * math.sin(2 * math.pi / sides)

    def update(self, dt):
        self.angle += self.omega * dt

    def pts(self):
        a = self.angle + np.arange(self.k) * 2 * math.pi / self.k
        return np.stack([np.cos(a), np.sin(a)], 1) * self.R

    def depth(self, x, r):
        a = self.angle + (np.arange(self.k) + .5) * 2 * math.pi / self.k
        N = np.stack([np.cos(a), np.sin(a)], 1)
        s = x @ N.T + np.asarray(r)[:, None] - self.ap
        j = s.argmax(1)
        return s[np.arange(len(x)), j], -N[j]


class RoundBox(Circle):
    """square with round corners (a round brush reaches every spot)"""

    def __init__(self, h=ARENA, c=175.0, e=1.0):
        self.h, self.c, self.e = h, c, e
        self.area = 4 * h * h - (4 - math.pi) * c * c

    def pts(self):
        k = self.h - self.c
        out = []
        for sx, sy, a0 in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)):
            a = np.radians(np.linspace(a0, a0 + 90, 26))
            out.append(np.stack([sx * k + self.c * np.cos(a), sy * k + self.c * np.sin(a)], 1))
        return np.vstack(out)

    def depth(self, x, r):
        k = self.h - self.c
        a = np.abs(x) - k
        corner = (a > 0).all(1)
        q = np.hypot(a[:, 0], a[:, 1]) + 1e-9
        ax = a.argmax(1)
        flat = np.zeros_like(x)
        flat[np.arange(len(x)), ax] = 1
        n = np.where(corner[:, None], a / q[:, None], flat) * np.where(x < 0, -1, 1)
        return np.where(corner, q, a.max(1)) + r - self.c, -n


class Gate:
    """thin ring with one opening; its two ends are solid as well"""
    kick = 0.0
    TH = 5.0

    def __init__(self, R, angle, omega, half, hue):
        self.R, self.angle, self.omega, self.half, self.hue = R, angle, omega, half, hue
        self.on = False                          # only the innermost ring can be touched

    def update(self, dt):
        self.angle += self.omega * dt

    def touch(self, x, r):
        n = np.zeros_like(x)
        dep = np.full(len(x), -1.0)
        if self.on:
            q = np.hypot(x[:, 0], x[:, 1]) + 1e-9
            a = np.arctan2(x[:, 1], x[:, 0]) - self.angle
            solid = np.abs((a + math.pi) % (2 * math.pi) - math.pi) > self.half
            dep = np.where(solid, q + r - (self.R - self.TH / 2), -1.0)
            n = -x / q[:, None]
            for s in (-1, 1):
                b = self.angle + s * self.half
                d = x - np.array([math.cos(b), math.sin(b)]) * self.R
                w = np.hypot(d[:, 0], d[:, 1]) + 1e-9
                k = ~solid & (r + self.TH / 2 - w > dep)
                dep[k] = (r + self.TH / 2 - w)[k]
                n[k] = d[k] / w[k, None]
        m = np.nonzero(dep > 0)[0]
        return m, n[m], dep[m], self.omega * np.stack([-x[m, 1], x[m, 0]], 1)


# ---------------------------------------------------------------- base
class Scene:
    key = rule = label = ""
    glow = 0.75

    def __init__(self, seed, seconds=15.0, lead=0.0):
        """seconds = length of the clip this scene should fill; lead = part of it that only shows the rule"""
        self.T, self.lead = float(seconds), float(lead)
        self.climax = self.T - self.lead - style.HOLD       # when the arena should be full
        self.limit = self.climax * 1.35
        self.seed, self.rng = int(seed), np.random.default_rng(int(seed))
        self.notes = Notes(self.rng)
        self.t, self.done_at = 0.0, None
        self.hue = float(self.rng.random())
        self.fx = Fx(gravity=300)
        self.marks = []                          # ring flashes for the picture: (point, radius, colour, size)
        self.changes = [0.0]                     # moments when something visibly changed (split, break, growth)
        self.worst_wall, self.pairs_log = 0.0, []
        style.check_rule(self.rule)
        self.setup()

    def finish(self):
        if self.done_at is None:
            self.done_at = self.t

    @property
    def live(self):
        return self.done_at is None

    def substeps(self):
        return 4

    def frame(self, dt):
        if not self.live and self.t - self.done_at > .75:            # full: everything comes to rest
            self.t += dt
            return
        k = self.substeps()
        for _ in range(k):
            self.update(dt / k)
            self.t += dt / k
        self.fx.step(dt)
        if self.live and self.t > self.limit:
            self.finish()

    def changed(self):
        if self.live:
            self.changes.append(self.t)

    def progress(self):
        return 0.0

    def draw_fx(self, st):
        f = self.fx
        if len(f.life):
            k = np.clip(f.life / f.max, 0, 1)
            for p, r, c in zip(f.x, f.r * (.4 + .6 * k), f.col * k[:, None]):
                st.disc(p, r, c)
        for p, r, c, size in self.marks:
            st.flash(p, r, c, size)
        self.marks = []


class Crowd(Scene):
    """scenes with many balls"""
    full_at = 0.965
    hole_at = 11.0                               # and no black hole with a bigger radius is left

    def crowd(self, arena, gravity=0.0):
        self.arena = arena
        self.P = Pile(arena, (0, gravity), e=0.95, vmax=1100, iters=5)
        self.P.calm = 1.2
        self.h = np.zeros(0)                     # hue of every ball
        self.goal = np.zeros(0)                  # radius it is growing / shrinking to
        self.known = set()
        self.fullness, self.swell, self._chk, self.filling = 0.0, 1.0, 0.0, False

    def substeps(self):
        n = len(self.P)
        return 5 if n < 300 else 3 if n < 1200 else 2

    def put(self, x, v, r, h, start=1.0, cool=0.22):
        n = len(np.atleast_2d(x))
        self.P.add(x, v, np.asarray(r) * start, hsv_arr(np.broadcast_to(h, (n,)), .86), cool=cool)
        self.h = np.concatenate([self.h, np.broadcast_to(h, (n,))])
        self.goal = np.concatenate([self.goal, np.broadcast_to(np.asarray(r, float), (n,))])

    def double(self, idx, r, kick=110, cool=0.22):
        """each ball of idx becomes two balls that fly apart"""
        P, g = self.P, self.rng
        a = g.uniform(0, 2 * math.pi, len(idx))
        d = np.stack([np.cos(a), np.sin(a)], 1)
        off = d * (P.r[idx] * 0.5)[:, None]
        x, v = P.x[idx].copy(), P.v[idx].copy()
        s = g.choice([-1, 1], len(idx)) * g.uniform(.05, .12, len(idx))
        P.x[idx], P.v[idx], P.cool[idx] = x - off, v - d * kick, cool
        P.r[idx] *= 0.72
        self.put(x + off, v + d * kick, r, self.h[idx] + s, 0.5, cool)
        self.keep_in()
        for i in idx[:4]:
            self.marks.append((x[np.nonzero(idx == i)[0][0]], float(P.r[i]), P.col[i].copy(), 18 + 1.0 * float(P.r[i])))
        self.changed()

    def physics(self, dt):
        P, A = self.P, self.arena
        P.iters = 5 if len(P) < 700 else 8       # pressure must travel through a big crowd
        A.update(dt)
        goal = self.goal * self.swell
        P.r += (goal - P.r) * min(1.0, 9 * dt)
        hits = P.step(dt)
        if len(P) > 40:                          # the wall brakes a crowd that turns as a whole (or it leaves a hole in its middle)
            x, v = P.x, P.v
            w = float((x[:, 0] * v[:, 1] - x[:, 1] * v[:, 0]).sum() / ((x * x).sum() + 1))
            v -= min(1.0, 6 * dt) * w * np.stack([-x[:, 1], x[:, 0]], 1)
        self.keep_in()
        self.contacts(hits)
        return hits

    def keep_in(self):
        """the wall always has the last word (corners need several passes)"""
        P = self.P
        for _ in range(14):
            m, n, d = self.arena.touch(P.x, P.r)
            if not len(m) or d.max() < .01:
                break
            P.x[m] += n * d[:, None]

    def contacts(self, hits):
        """a soft note for every new contact between balls or with a wall"""
        P = self.P
        n = len(P)
        for _, m, imp in hits:
            if len(m) and imp.max() > 60:
                k = int(imp.argmax())
                self.notes.hit(self.t, P.x[m[k], 0], .35 + .35 * min(1, imp[k] / 600), self.progress())
        pr = P.pairs
        if len(pr) and pr.max() < n:
            if n < 400:
                now = {(int(a), int(b)) for a, b in pr}
                new = [q for q in now if q not in self.known]
                self.known = now
                if new:
                    self.notes.hit(self.t, P.x[new[0][0], 0], .45, self.progress())
            else:
                rel = np.hypot(*(P.v[pr[:, 0]] - P.v[pr[:, 1]]).T)
                k = int(rel.argmax())
                if rel[k] > (80 if self.live and not self.filling else 22):
                    self.notes.hit(self.t, P.x[pr[k, 0], 0], .4, self.progress())
        else:
            self.known = set()

    def measure(self):
        """part of the arena that is covered by balls (the tiny gaps between touching balls count as covered)"""
        g = np.zeros((220, 220), np.uint8)
        A = ARENA * 1.05
        q = 220 / (2 * A)
        for (x, y), r in zip(((self.P.x + A) * q * 16).astype(int).tolist(), (self.P.r * 1.2 * q * 16 + 8).astype(int).tolist()):
            cv2.circle(g, (x, y), r, 1, -1, cv2.LINE_8, 4)
        m = np.zeros_like(g)
        cv2.fillPoly(m, [((self.arena.pts() * .985 + A) * q * 16).astype(np.int32)], 1, cv2.LINE_8, 4)
        m = cv2.erode(m, np.ones((5, 5), np.uint8))
        self.hole = float(cv2.distanceTransform(((g == 0) & (m > 0)).astype(np.uint8), cv2.DIST_L2, 5).max()) / q
        return float(g[m > 0].mean())

    def fill_up(self, dt):
        """last gaps: every ball swells a little until the arena is completely full"""
        self.filling = True
        self._chk -= dt
        if self._chk <= 0:
            self._chk = 0.12
            f = self.measure()
            if f > self.fullness + .004:         # the last gaps are visibly closing
                self.fullness = f
                self.changed()
            if f >= self.full_at and self.hole < self.hole_at:
                self.finish()
        self.swell = min(1.12, self.swell + 0.035 * dt)

    def audit(self):
        """worst wall and overlap error of this frame, for the quality report"""
        P = self.P
        d, _ = self.arena.depth(P.x, P.r)
        self.worst_wall = max(self.worst_wall, float(d.max()))
        pr = P.pairs
        if self.live and len(pr) and pr.max() < len(P):
            i, j = pr[P.cool[pr].max(1) < -.2].T                 # not the pairs that were one ball a moment ago
            if len(i):
                o = 1 - np.hypot(*(P.x[i] - P.x[j]).T) / (P.r[i] + P.r[j])
                self.pairs_log.append(float(np.percentile(o, 95)))

    def number(self):
        return f"{len(self.P):,}"


# ================================================================ 1. every bounce doubles the balls
class Split(Crowd):
    key, rule, label = "split", "Every bounce splits the ball", "BALLS"

    def setup(self):
        r = self.rng
        self.END = int(r.integers(1200, 1800) * min(1.3, (self.T / 15) ** .4))
        k = int(r.choice([0, 5, 6, 6, 8]))
        turn = float(r.choice([-1, 1]) * r.uniform(.12, .24))
        self.crowd(Polygon(k, R=ARENA * {5: 1.05, 6: 1.04, 8: 1.02}[k], omega=turn, angle=float(r.uniform(0, 6.28))) if k else Circle())
        self.R0 = float(r.uniform(54, 62))
        self.R1 = math.sqrt(.82 * self.arena.area / math.pi / self.END)
        self.SPEED = 14300 / self.climax
        a = float(r.uniform(.5, 1.1))
        self.put([[0, -120]], [math.cos(a) * self.SPEED, math.sin(a) * self.SPEED], self.R0, self.hue)

    def size(self, n):
        return max(self.R1 * .9, self.R0 * n ** (-math.log(self.R0 / self.R1) / math.log(self.END)))

    def progress(self):
        return min(1.0, math.log(len(self.P)) / math.log(self.END))

    def update(self, dt):
        P = self.P
        hits = self.physics(dt)
        if not self.live:
            P.v *= 1 - 5 * dt
            self.arena.omega *= 1 - 5 * dt
            return
        n = len(P)
        early = 1.25 if self.t < self.T / 3 else 1.0                  # a quick start
        speed = self.SPEED * early * n ** -.10                                # more balls, smaller balls, calmer balls
        P.min_speed = speed * max(0, 1 - 1.8 * n / self.END)
        if n < 400:                              # few balls: constant speed, the rhythm stays even
            q = np.hypot(P.v[:, 0], P.v[:, 1]) + 1e-9
            P.v *= (1 + (speed / q - 1) * min(1, 6 * dt))[:, None]
        for _, m, imp in hits:
            m = np.unique(m[(P.cool[m] <= 0)])[:max(0, 4200 - n)]
            if len(m):
                self.goal[:] = np.minimum(self.goal, self.size(n + len(m)))
                self.notes.hit(self.t, P.x[m[0], 0], .85, self.progress(), big=True)
                self.double(m, self.size(n + len(m)), kick=speed * .3, cool=.021 * self.climax)
        if n > .35 * self.END:
            P.v *= 1 - 2.5 * dt                  # fast balls in the middle would press the crowd outwards like hot gas
        if len(P) >= .75 * self.END:
            self.fill_up(dt)

    def draw(self, st, dt):
        P = self.P
        st.balls(P.x, P.r, P.col, trail=.5 if len(P) < 1200 else 0)
        self.draw_fx(st)
        st.draw_flashes(dt)
        st.outline(self.arena.pts(), hsv(self.hue + .5 + self.t * .02, .75), 5)


# ================================================================ 2. every broken ring doubles the balls
class Rings(Crowd):
    key, rule, label = "rings", "Every broken ring doubles the balls", "BALLS"
    full_at = 0.95

    def setup(self):
        r = self.rng
        self.N = int(r.choice([9, 10, 10])) if self.T < 24 else 11
        self.span = float(r.choice([-1, 1]) * r.uniform(.45, .95))       # colours of the rings
        self.crowd(Circle(), gravity=260)
        self.k = 0
        self.gates = []
        R = np.linspace(82, 372, self.N)
        for i in range(self.N):
            g = Gate(float(R[i]), float(r.uniform(0, 6.28)), (1 if i % 2 else -1) * float(r.uniform(.7, 1.1)), 0,
                     self.hue + i / self.N * self.span)
            g.half = self.need(i) * .8
            self.gates.append(g)
        self.P.bodies = self.gates[:1]
        self.lit = 0.0                           # a touched ring lights up
        self.gates[0].on = True
        self.since = 0.0
        self.beat = (self.climax - 2.4) / self.N        # one ring after the other, always the same time apart
        self.put([[0, -10]], [330, 90], self.size(0), self.hue + .5)

    def size(self, k):
        R = self.gates[k].R if k < self.N else ARENA
        phi = .12 + .72 * (k / self.N) ** 1.6
        return min(27.0, R * math.sqrt(phi / 2 ** k))

    def need(self, k):
        """half opening a ball of this stage just fits through"""
        R = np.linspace(82, 372, self.N)[k]
        phi = .12 + .72 * (k / self.N) ** 1.6
        rb = min(27.0, R * math.sqrt(phi / 2 ** k))
        return math.asin(min(.95, (rb * 1.12 + Gate.TH / 2) / R))

    def progress(self):
        return self.k / self.N

    def update(self, dt):
        P = self.P
        for g in self.gates[self.k + 1:]:
            g.update(dt)
        hits = self.physics(dt)
        self.lit = max(0.0, self.lit - 5 * dt)
        if not self.live:
            P.v *= 1 - 5 * dt
            self.arena.omega *= 1 - 5 * dt
            return
        if any(len(m) and imp.max() > 60 for _, m, imp in hits):
            self.lit = 1.0
            self.changed()
        P.min_speed = 420 * max(0, 1 - 1.3 * self.k / self.N)
        P.g[1] = 260 * (1 - .8 * self.k / self.N)
        self.since += dt
        if self.k >= self.N:
            P.g[1] = P.min_speed = 0             # no drive any more: a driven crowd spins and keeps a hole in its middle
            P.v *= 1 - 1.2 * dt
            if self.since > .5:                 # give the last wave time to spread
                self.fill_up(dt)
            return
        g = self.gates[self.k]
        u = float(np.clip((self.t - (self.k + .45) * self.beat) / (.3 * self.beat), 0, 1))
        if self.since < .45 * self.beat:
            u = 0.0
        g.half = self.need(self.k) * (.8 + .5 * u)
        if u > .3:
            self.meet(g, dt)
        q = np.hypot(P.x[:, 0], P.x[:, 1])
        if q.max() > g.R:
            self.broke(g, int(q.argmax()))

    def meet(self, g, dt):
        """the open ring turns towards the place where the next ball will arrive"""
        P = self.P
        x, v = P.x, P.v
        a = (v * v).sum(1) + 1e-6
        b = (x * v).sum(1)
        eta = (-b + np.sqrt(np.maximum(0, b * b - a * ((x * x).sum(1) - (g.R - P.r) ** 2)))) / a
        p = x + v * eta[:, None] + .5 * P.g * (eta ** 2)[:, None]
        d = (np.arctan2(p[:, 1], p[:, 0]) - g.angle + math.pi) % (2 * math.pi) - math.pi
        ok = np.abs(d) < 5 * eta + .1
        cost = np.where(ok, eta, 9 + np.abs(d))
        i = int(cost.argmin())
        want = float(np.clip(d[i] / max(.03, eta[i]), -5, 5))
        g.omega += (want - g.omega) * min(1, 25 * dt)

    def broke(self, g, i):
        P = self.P
        self.notes.hit(self.t, P.x[i, 0], 1.0, self.progress(), big=True)
        a = np.linspace(g.angle + g.half, g.angle + 2 * math.pi - g.half, int(30 + g.R / 5))
        self.fx.burst(np.stack([np.cos(a), np.sin(a)], 1) * g.R, hsv(g.hue), speed=190, r=4.0, life=.7, rng=self.rng)
        self.marks.append(((0, 0), g.R, np.array(hsv(g.hue)), 34))
        g.on = False
        self.k += 1
        self.since = 0.0
        if self.k < self.N:
            self.gates[self.k].on = True
        self.P.bodies = self.gates[self.k:self.k + 1]
        self.goal[:] = self.size(self.k)
        self.double(np.arange(len(P)), self.size(self.k), kick=120)

    def draw(self, st, dt):
        P = self.P
        st.balls(P.x, P.r, P.col, trail=.5 if len(P) < 1200 else 0)
        for i, g in enumerate(self.gates):
            if i >= self.k:
                st.arc(g.R, g.angle + g.half, g.angle + 2 * math.pi - g.half, hsv(g.hue, .82 - (.5 * self.lit if i == self.k else 0)),
                       Gate.TH + (3 * self.lit if i == self.k else 0))
        self.draw_fx(st)
        st.draw_flashes(dt)
        st.outline(self.arena.pts(), hsv(self.hue + .9 + self.t * .02, .75), 5)


# ================================================================ 3. every bounce makes the brush bigger
class Turf(Scene):
    key, rule, label = "turf", "Every bounce makes the brush bigger", "PAINTED"
    glow = 0.55
    RMAX = 150.0

    def setup(self):
        r = self.rng
        self.arena = RoundBox()
        self.long = self.T > 24                                      # long clips: more and thinner brushes, so it never gets dull
        self.K = 5 if self.long else int(r.choice([3, 4]))
        self.RMAX = {3: 145.0, 4: 118.0, 5: 104.0}[self.K]
        self.v0 = 420.0
        a = r.uniform(0, 6.28) + np.arange(self.K) * 2 * math.pi / self.K
        self.x = np.stack([np.cos(a), np.sin(a)], 1) * 170
        b = r.uniform(0, 6.28, self.K)
        self.v = np.stack([np.cos(b), np.sin(b)], 1)
        self.r = np.full(self.K, {3: 16.0, 4: 13.0, 5: 8.0}[self.K])
        self.goal, self.r0 = self.r.copy(), float(self.r[0])
        self.hues = self.hue + np.arange(self.K) / self.K
        self.paint = np.zeros((style.H, style.CROP, 3), np.uint8)
        self.cover = np.zeros((style.BASE_H, style.BASE_CROP), np.uint8)
        m = np.zeros_like(self.cover)
        cv2.fillPoly(m, [np.array([style.Stage.P1(q) for q in self.arena.pts()], np.int32).reshape(-1, 1, 2)], 1, cv2.LINE_8, style.SHIFT)
        self.clip = np.zeros((style.H, style.CROP, 3), np.uint8)      # paint never leaves the arena
        cv2.fillPoly(self.clip, [style.Stage.Ps(self.arena.pts())], (255, 255, 255), cv2.LINE_AA, style.SHIFT)
        self.need = cv2.erode(m, np.ones((7, 7), np.uint8)) > 0      # the outline itself covers the rim
        self.total = int(self.need.sum())
        self.left = self.total
        self._c = 0
        self.path = [[] for _ in range(self.K)]
        self.spots = [None] * self.K
        self.splats = []                         # paint that spreads where a brush hits the wall: [point, size, colour, age]

    def progress(self):
        return 1 - self.left / self.total

    def grow(self, i):
        # small steps at first, bigger ones towards the climax; a bounce always makes the brush bigger
        plan = np.interp((self.t + self.lead) / self.T, [0, 1 / 3, 2 / 3, .78, .88], [self.r0, 13, 32, 70, self.RMAX] if self.long else [self.r0, 24, 50, 95, self.RMAX])
        self.goal[i] = min(self.RMAX, self.goal[i] * float(np.clip((plan / self.goal[i]) ** .6, 1.02, 1.22)))
        self.changed()

    def bounce(self, i, n):
        vn = float(self.v[i] @ n)
        if vn < 0:
            w = self.v[i] - 2 * vn * n
            a = math.atan2(w[1], w[0])
            if self.spots[i] is not None:                              # the finale: bounces lean towards the last black spot
                lean = 1.0 if self.progress() < .95 else 1.5
                q = self.spots[i] - self.x[i]
                a += float(np.clip((math.atan2(q[1], q[0]) - a + math.pi) % (2 * math.pi) - math.pi, -lean, lean))
            else:
                a += self.rng.normal(0, .10)                          # a rough wall: the paths never repeat
            w = np.array([math.cos(a), math.sin(a)])
            if w @ n < .12:
                w = w + n * .3
            self.v[i] = w / np.linalg.norm(w)
            return True
        return False

    def update(self, dt):
        self.r += (self.goal - self.r) * min(1, 8 * dt)
        # speed follows the plan: 30% painted after a third of the clip, 70% after two thirds, 100% just before the end
        clip = (self.t + self.lead) / self.T
        plan = float(np.interp(clip + .03, [self.lead / self.T, 1 / 3, 2 / 3, .82, .87], [0, .30, .70, .97, 1.0]))
        want = float(np.clip(420 + 5200 * (plan - self.progress()), float(np.interp(clip, [.66, .85], [230, 850])), 1250 + 1300 * max(0.0, (self.progress() - .9) / .1))) * (.75 if self.long else 1)
        if not self.live:
            want = 300.0 * max(0.0, 1 - (self.t - self.done_at) / .7)
        self.v0 += (want - self.v0) * min(1, 4 * dt)
        self.x += self.v * self.v0 * dt
        for i in range(self.K):
            for j in range(i):
                d = self.x[i] - self.x[j]
                q = float(np.hypot(*d)) + 1e-9
                o = self.r[i] + self.r[j] - q
                if o > 0:
                    u = d / q
                    self.x[i] += u * o / 2
                    self.x[j] -= u * o / 2
                    if (self.v[i] - self.v[j]) @ u < 0:
                        self.bounce(i, u)
                        self.bounce(j, -u)
                        self.grow(i)
                        self.grow(j)
                        p = self.x[j] + u * self.r[j]
                        self.marks.append((p, 6, np.array((255, 255, 255)), 40))
                        self.notes.hit(self.t, p[0], .9, self.progress(), big=True)
        for _ in range(3):
            m, n, d = self.arena.touch(self.x, self.r)
            for k, i in enumerate(m):
                self.x[i] += n[k] * d[k]
                if self.bounce(i, n[k]):
                    self.grow(i)
                    self.notes.hit(self.t, self.x[i, 0], .7, self.progress())
                    self.splats.append([self.x[i] - n[k] * self.r[i], float(self.r[i]) * 1.05, self.color(i), 0.0])
                    self.marks.append((self.x[i] - n[k] * self.r[i], 5, np.array(self.color(i)), 30))
        for q in self.splats:
            q[3] += dt / .22
            rad = q[1] * (1 - (1 - min(1.0, q[3])) ** 2) * style.S * style.ONE
            p = style.Stage.P(q[0])
            cv2.circle(self.paint, p, int(rad), tuple(int(v * .93) for v in q[2]), -1, cv2.LINE_AA, style.SHIFT)
            cv2.circle(self.cover, style.Stage.P1(q[0]), int(rad / style.K), 1, -1, cv2.LINE_8, style.SHIFT)
        self.splats = [q for q in self.splats if q[3] < 1]
        for i in range(self.K):
            c, p = self.color(i), style.Stage.P(self.x[i])
            r = self.r[i] * style.S * style.ONE
            cv2.circle(self.paint, p, int(r), tuple(int(v * .42) for v in c), -1, cv2.LINE_AA, style.SHIFT)
            self.path[i] = [q for q in self.path[i] if math.hypot(q[0] - p[0], q[1] - p[1]) < 1.1 * r][-60:] + [p]
            cv2.polylines(self.paint, [np.array(self.path[i][:-1][::4] + [p], np.int32).reshape(-1, 1, 2)], False, tuple(int(v * .93) for v in c),
                          max(1, int(2 * r / style.ONE - 5 * style.K)), cv2.LINE_AA, style.SHIFT)
            cv2.circle(self.cover, style.Stage.P1(self.x[i]), int(r / style.K), 1, -1, cv2.LINE_8, style.SHIFT)
        self._c += 1
        if self.live and self._c % 12 == 0:
            hole = (self.cover == 0) & self.need
            self.left = int(hole.sum())
            if 0 < self.left < .55 * self.total:                     # every brush looks for its own black area
                far = cv2.distanceTransform(cv2.resize(hole.astype(np.uint8), None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA), cv2.DIST_L2, 3)
                y, x = np.nonzero(hole)
                k = self.rng.integers(len(x), size=self.K)
                _, big, _, top = cv2.minMaxLoc(far)
                for i in range(self.K):
                    q = (top[0] * 4 + 2, top[1] * 4 + 2) if i == 0 and big > 0 else (x[k[i]], y[k[i]])
                    p = ((np.array(q, float) - (style.BASE_CROP / 2, style.BASE_H / 2)) / style.S1)[None]
                    rad = self.r[i:i + 1]
                    for _ in range(3):               # where the brush has to stand to reach it
                        m, n, d = self.arena.touch(p, rad)
                        if len(m):
                            p = p + n * d[:, None]
                    self.spots[i] = p[0]
            if self.left == 0:
                self.finish()

    def color(self, i):
        return hsv(self.hues[i] + self.t * .035, .88)

    def audit(self):
        d, _ = self.arena.depth(self.x, self.r)
        self.worst_wall = max(self.worst_wall, float(d.max()))

    def number(self):
        return "100%" if self.left == 0 else f"{min(99.9, int(1000 * self.progress()) / 10):.1f}%"

    def draw(self, st, dt):
        cv2.max(st.img, cv2.min(self.paint, self.clip), dst=st.img)
        for i in range(self.K):
            st.disc(self.x[i], self.r[i], self.color(i))
            st.disc(self.x[i], self.r[i] - 2, (255, 255, 255), thick=4)
        st.draw_flashes(dt)
        self.draw_fx(st)
        st.outline(self.arena.pts(), hsv(self.hue + .1 + self.t * .02, .5), 6)


SCENES = {c.key: c for c in (Split, Rings, Turf)}
