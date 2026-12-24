"""Physics scenes made from the idea list. One class = one idea = its own simulation, rule, question, goal and ending.

Every number on screen is measured in the simulation (matter.py): litres, metres and newtons are real values of the model.
"""
import math

import cv2
import numpy as np

import ideas
import pro
import style
from matter import BODY, G, GRAIN, M, WATER, Matter
from style import SHIFT, hsv_arr

IDEAS = ideas.load()
SCENES = {}


def scene(number):
    def deco(cls):
        row = IDEAS[number]
        if row["decision"] != "keep":
            raise ValueError(f"idea {number} is a {row['decision']}")
        cls.idea, cls.key, cls.rule, cls.label = number, f"idea|{number}", row["rule_on_screen"], row["counter"]
        cls.question, cls.kind = row["question"], row["physics_type"]
        SCENES[number] = cls
        return cls
    return deco


def hsv(h, s=.85, v=1.0):
    return np.array(style.hsv(h % 1, s, v), float)


def grid(x0, x1, y0, y1, s):
    return np.stack(np.meshgrid(np.arange(x0, x1 + 1e-6, s), np.arange(y0, y1 + 1e-6, s)), -1).reshape(-1, 2)


class Lab(pro.Scene):
    glow = 0.7
    outside = 0
    box = [(-396, -396), (-396, 396), (396, 396), (396, -396)]

    def frame(self, dt):
        """the world keeps moving after the climax: water and pieces must not freeze in the air"""
        self.update(dt)
        for t, x, y, sp, i, j in self.touches:
            self.sound(self.t + t, x, y, sp, int(i), int(j))
        self.t += dt
        self.fx.step(dt)
        self.worst_wall = max(self.worst_wall, self.m.deep - self.skin)
        if self.live and self.t > self.limit:
            self.finish()

    skin = 0.0
    touches = ()

    def step(self, dt):
        self.touches = self.m.step(dt)

    def sound(self, t, x, y, sp, i, j):
        if sp > 130:
            self.notes.hit(t, x, min(1.0, .25 + sp / 1100), self.progress())

    def crack(self, x, y, col=(255, 255, 255), size=40):
        """a break: note with body, small ring, new event"""
        self.notes.hit(self.t, x, 1.0, self.progress(), big=True)
        self.marks.append(((x, y), 8, col, size))
        self.changed()

    def audit(self):
        x, r = self.m.x[:self.m.n], self.m.r[:self.m.n]
        if len(x):
            self.outside = max(self.outside, int(((np.abs(x) + r[:, None]).max(1) > 402).sum()) * 50)


# ---------------------------------------------------------------- drawing helpers
def poly(st, pts, col, edge=None, thick=3):
    p = [st.Ps(pts)]
    cv2.fillPoly(st.img, p, style._bgr(col), cv2.LINE_AA, SHIFT)
    if edge is not None:
        cv2.polylines(st.img, p, True, style._bgr(edge), max(1, int(round(thick * style.S))), cv2.LINE_AA, SHIFT)


def lines(st, segs, col, thick=5):
    for s in segs:
        a, b = st.P(s[:2]), st.P(s[2:])
        cv2.line(st.img, a, b, style._bgr(col), max(1, int(round(thick * style.S))), cv2.LINE_AA, SHIFT)


def liquid(st, x, v, sp, deep=(10, 60, 235), light=(40, 215, 255), foam=.75):
    """particles as one smooth liquid: darker inside, a bright skin, white foam where it is fast"""
    f = 2
    w, h = style.BASE_CROP // f, style.BASE_H // f
    P = np.asarray(x) * style.S1 / f + (w / 2, h / 2)
    k = np.rint(P).astype(int)
    ok = (k[:, 0] >= 0) & (k[:, 0] < w) & (k[:, 1] >= 0) & (k[:, 1] < h)
    a, s = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    u = P[ok] - np.floor(P[ok])
    b = np.floor(P[ok]).astype(int)
    fast = np.clip((np.hypot(*np.asarray(v)[ok].T) - 350) / 700, 0, 1)
    for dx in (0, 1):
        for dy in (0, 1):
            q = (u[:, 0] if dx else 1 - u[:, 0]) * (u[:, 1] if dy else 1 - u[:, 1])
            i = (np.minimum(b[:, 1] + dy, h - 1), np.minimum(b[:, 0] + dx, w - 1))
            np.add.at(a, i, q)
            np.add.at(s, i, q * fast)
    sig = sp * style.S1 / f * .62
    full = 1 / (sp * style.S1 / f) ** 2                      # value inside calm liquid
    a, s = cv2.GaussianBlur(a, (0, 0), sig) / full, cv2.GaussianBlur(s, (0, 0), sig * 1.3) / full
    inner = cv2.GaussianBlur(a, (0, 0), sig * 1.6)
    skin = np.clip(1.25 - inner * 1.25, 0, 1) ** 1.2         # colours are smooth: small picture, enlarged; only the edge is drawn in full size
    white = np.clip(s, 0, 1) * foam
    col = np.stack([(deep[c] + (light[c] - deep[c]) * skin) * (1 - white) + 255 * white for c in range(3)], 2)
    ys = np.nonzero(a.max(1) > .2)[0]
    if not len(ys):
        return
    y0, y1 = max(0, ys[0] - 3), min(h, ys[-1] + 4)
    z = f * style.K
    size = (style.CROP, (y1 - y0) * z)
    big = cv2.resize(a[y0:y1], size, interpolation=cv2.INTER_CUBIC)
    alpha = cv2.convertScaleAbs(cv2.max(cv2.addWeighted(big, 7 / style.K ** .5, big, 0, .5 - .42 * 7 / style.K ** .5), 0), alpha=255)
    alpha = cv2.merge([alpha] * 3)
    col = cv2.resize(np.clip(col[y0:y1], 0, 255).astype(np.uint8), size, interpolation=cv2.INTER_LINEAR)
    out = st.img[y0 * z:y1 * z]
    out[:] = cv2.add(cv2.multiply(out, cv2.bitwise_not(alpha), scale=1 / 255), cv2.multiply(col, alpha, scale=1 / 255))


# ---------------------------------------------------------------- 1: can the dam hold 10,000 litres?
@scene(1)
class Dam(Lab):
    """a brick wall with mortar holds a rising lake; every mortar joint breaks at its own real force"""
    glow = .6
    hard = 1.0
    BR = 9.0                                                  # particle radius of the bricks

    def setup(self):
        r = self.rng
        self.m = m = Matter(cap=4200, visc=.02, sub=10, iters=3)
        self.dam_x = float(r.uniform(20, 60))
        self.rows, d = int(r.integers(15, 18)), 2 * self.BR
        m.walls(self.box, closed=True)
        self.bricks, per, base = [], {}, 396 - self.BR
        nx = 4                                                # particles across the wall (two bricks side by side or one long one)
        for y in range(self.rows * 2):
            row = y // 2
            for x in range(nx):
                i = int(m.add((self.dam_x + x * d, base - y * d * 1.0), self.BR, BODY, density=2100, mu=.7, body=0)[0])
                per[x, y] = i
        name = lambda x, y: (y // 2, 0 if (y // 2) % 2 else x // 2)                    # noqa: E731  odd rows: one long brick
        strength = float(r.uniform(26000, 36000)) * self.hard      # newton per mortar bond
        self.name = {}
        for (x, y), i in per.items():
            self.name[i] = name(x, y)
            for dx, dy in ((1, 0), (0, 1), (1, 1), (-1, 1)):
                j = per.get((x + dx, y + dy))
                if j is None:
                    continue
                same = name(x, y) == name(x + dx, y + dy)
                m.bond(i, j, 1e-9 if same else 1e-8, np.inf if same else strength * r.uniform(.6, 1.4), np.inf if same else 1.35)
        for x in range(nx):                                   # the lowest row stands in the ground
            m.w[per[x, 0]] = m.w[per[x, 1]] = 0
        for b in sorted(set(self.name.values())):
            k = sorted(((x, y) for (x, y) in per if name(x, y) == b))
            xs, ys = [q[0] for q in k], [q[1] for q in k]
            self.bricks.append(([per[min(xs), min(ys)], per[max(xs), min(ys)], per[max(xs), max(ys)], per[min(xs), max(ys)]], r.uniform(.8, 1)))
        self.litres_each = (m.sp / M) ** 2 * 1000
        self.top = base - (self.rows * 2 - 1) * d - self.BR
        room = (self.dam_x - self.BR + 396) * (396 - self.top)
        self.rate = room / (m.sp ** 2) / max(4.0, self.climax * 1.12)                   # litres per second: full near the climax
        self.owed, self.number_, self.burst, self.cracks = 0.0, 0, None, 0
        self.houses = []
        for k in range(3):                                    # small houses in the valley
            b, x0 = m.new_body(), self.dam_x + 150 + k * 82
            q = m.add(grid(x0, x0 + 36, 396 - 9 - 36, 396 - 9, 18), 9, BODY, density=500, mu=.6, body=b + 1)
            for a in range(len(q)):
                for c in range(a + 1, len(q)):
                    m.bond(q[a], q[c])
            self.houses.append((q, hsv(.08 + .09 * k, .75, 1)))

    def update(self, dt):
        m = self.m
        if self.burst is None:
            self.owed += self.rate * dt
            while self.owed >= 1 and m.n < 4100:
                self.owed -= 1
                m.add((self.rng.uniform(-385, self.dam_x - 90), -385 + self.rng.uniform(0, 9)), m.sp / 2, WATER, density=1000, v=(0, 500))
        n0 = len(m.rest) - m.alive.sum()
        was = m.alive.copy()
        self.step(dt)
        for k in np.nonzero(was & ~m.alive)[0]:
            p = m.x[m.link[k]].mean(0)
            if self.cracks % 3 == 0:
                self.crack(*p, (255, 220, 150), 26)
            self.cracks += 1
        w = m.kind[:m.n] == WATER
        x = m.x[:m.n]
        calm = np.abs(m.v[:m.n, 1]) < 330                      # rain that is still falling is not in the lake yet
        self.behind = int((w & calm & (x[:, 0] < self.dam_x)).sum() * self.litres_each)
        past = int((w & (x[:, 0] > self.dam_x + 100)).sum())
        if self.burst is None:
            if self.behind // 100 != self.number_ // 100:
                self.changed()
            self.number_ = max(self.number_, self.behind)
            if self.cracks >= 6 and past > 25:
                self.burst = self.t
                self.crack(self.dam_x, 0, (255, 255, 255), 90)
        elif self.t - self.burst > 1.6:
            self.finish()

    def progress(self):
        return min(1.0, self.number_ / 12000)

    def number(self):
        return f"{self.number_ // 10 * 10:,}"

    def draw(self, st, dt):
        m = self.m
        st.outline(self.box, hsv(.55 + .1 * self.progress(), .75, 1), 5)
        w = m.kind[:m.n] == WATER
        if w.any():
            liquid(st, m.x[:m.n][w], m.v[:m.n][w], m.sp)
        st.calm = 0
        for c, lum in self.bricks:
            p, mid = m.x[c], m.x[c].mean(0)
            u = p - mid
            q = mid + u + np.sign(u @ np.stack([_unit(p[1] - p[0]), _unit(p[3] - p[0])], 1)) @ np.stack([_unit(p[1] - p[0]), _unit(p[3] - p[0])]) * (self.BR - 1.3)
            poly(st, q, np.array((235, 92, 42)) * lum * .55, np.array((255, 130, 60)) * lum, 2.5)
        for q, col in self.houses:
            p = m.x[q].reshape(3, 3, 2)
            a, b = _unit(p[0, 2] - p[0, 0]), _unit(p[2, 0] - p[0, 0])
            c = [p[0, 0] - 9 * a + 6 * b, p[0, 1] - 11 * b, p[0, 2] + 9 * a + 6 * b, p[2, 2] + 9 * a + 9 * b, p[2, 0] - 9 * a + 9 * b]
            poly(st, c, col * .35, col, 3)
            poly(st, p[1, 1] + 6 * b + np.array([-7 * a - 7 * b, 7 * a - 7 * b, 7 * a + 7 * b, -7 * a + 7 * b]), (255, 235, 150))
        self.draw_fx(st)
        st.draw_flashes(dt)


def _unit(v):
    return v / (math.hypot(*v) + 1e-9)


# ---------------------------------------------------------------- 2: how long until the last grain falls?
@scene(2)
class Hourglass(Lab):
    glow = .6
    R = 6.4

    def setup(self):
        r = self.rng
        self.m = m = Matter(cap=3000, sub=8, iters=2, hit=90)
        self.neck = float(r.uniform(37, 40)) * (1.0 if self.T < 20 else .72)
        self.half = [(-250, -385), (-250, -300), (-self.neck, -26), (-self.neck, 26), (-250, 300), (-250, 385)]
        left = np.array(self.half, float)
        self.outer = np.vstack([left, (left * (-1, 1))[::-1]])
        m.walls(self.outer, closed=True)
        p = grid(-238, 238, -350, -60, self.R * 2.03)
        wide = np.interp(p[:, 1], [-300, -26], [250, self.neck])
        slope = 1.27
        p = p[np.abs(p[:, 0]) < wide - self.R * slope - 2]
        self.m.add(p + r.normal(0, .5, p.shape), self.R, GRAIN, density=1600, mu=.45)
        self.total = self.last = m.n
        band = ((p[:, 1] - p[:, 1].min()) / np.ptp(p[:, 1]) * 5.999).astype(int)
        self.col = hsv_arr((self.hue + band * .13) % 1, .85, 1.0)
        self.empty, self.angle, self.left = None, 0.0, self.total

    def update(self, dt):
        m = self.m
        if self.empty is None or self.t - self.empty < .5:
            self.step(dt)
        else:                                                  # the glass turns over: the sand feels the turning gravity
            u = min(1.0, (self.t - self.empty - .5) / 1.3)
            self.angle = math.pi * (u * u * (3 - 2 * u))
            m.g[:] = G * math.sin(self.angle), G * math.cos(self.angle)
            self.step(dt)
            if u >= 1:
                self.finish()
        if self.empty is None:
            self.left = int((m.x[:m.n, 1] < 0).sum())
            if self.left != self.last:
                self.changed()
                self.last = self.left
            if self.left == 0:
                self.empty = self.t
                self.crack(0, 40, (255, 255, 255), 60)

    def sound(self, t, x, y, sp, i, j):
        if sp > 210:
            self.notes.hit(t, x, min(.8, .2 + sp / 1400), self.progress())

    def progress(self):
        return 1 - self.left / self.total

    def number(self):
        return f"{self.left:,}"

    def turn(self, x):
        c, s = math.cos(self.angle), math.sin(self.angle)
        return np.asarray(x) @ np.array([[c, s], [-s, c]])

    def audit(self):
        x = self.turn(self.m.x[:self.m.n])
        self.outside = max(self.outside, int((np.hypot(*x.T) > 470).sum()) * 50)

    def draw(self, st, dt):
        m = self.m
        x = self.turn(m.x[:m.n])
        st.balls(x, m.r[:m.n], self.col, .4)
        st.calm = .35
        glass = hsv((self.hue + .45) % 1, .45, 1)
        st.outline(self.turn(self.outer), glass, 5)
        for s in (-1, 1):                                      # wooden ends
            poly(st, self.turn([(-285, s * 389), (285, s * 389), (285, s * 400), (-285, s * 400)]), glass * .8)
        self.draw_fx(st)
        st.draw_flashes(dt)


# ---------------------------------------------------------------- 3: from what height does jelly tear?
@scene(3)
class Jelly(Lab):
    """a soft block falls from higher and higher; only the landing can tear it: a beam lifts every part with the same force"""
    glow = .75
    hard = .81
    SP, N = 20.0, 12

    def setup(self):
        r, n = self.rng, self.N
        self.m = m = Matter(cap=600, sub=14, iters=4, hit=70, bodyr=.6)
        m.walls(self.box, closed=True)
        p = grid(0, (n - 1) * self.SP, 0, (n - 1) * self.SP, self.SP)
        p += np.array([-(n - 1) * self.SP / 2 + r.uniform(-15, 15), 396 - self.SP / 2 - (n - 1) * self.SP])
        self.q = m.add(p, self.SP * .5, BODY, density=1050, mu=.6, body=0)
        ix, soft = np.arange(n * n).reshape(n, n), float(r.uniform(3, 4.5)) * 1e-6
        tear = float(r.uniform(1.5, 1.62)) * self.hard
        for a, b, k in ((ix[:, :-1], ix[:, 1:], 1), (ix[:-1], ix[1:], 1), (ix[:-1, :-1], ix[1:, 1:], 1.6), (ix[1:, :-1], ix[:-1, 1:], 1.6)):
            m.bond(a.ravel(), b.ravel(), soft * k, np.inf, tear * r.uniform(.94, 1.06, a.size))
        self.plan = [1.0, 2.0, 3.0, 4.0, 5.0, 5.4] if self.T < 20 else list(np.arange(.5, 5.5, .35))
        self.k, self.state, self.since, self.h, self.torn, self.up, self.beam = 0, "lift", 0.0, 0.0, None, 0.0, 0.0
        self.hue = float(r.choice([.93, .33, .80, .48]))

    def whole(self):
        """share of the jelly that is still one piece"""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        a = self.m.link[self.m.alive]
        g = connected_components(coo_matrix((np.ones(len(a)), (a[:, 0], a[:, 1])), shape=(self.m.n, self.m.n)), False)[1]
        return np.bincount(g).max() / self.m.n

    def update(self, dt):
        m = self.m
        self.since += dt
        x, v = m.x[:m.n], m.v[:m.n]
        lifting = self.state == "lift" and self.torn is None
        self.beam += (lifting - self.beam) * min(1, 12 * dt)
        if lifting:
            goal, now = self.plan[self.k] * M, 396 - float((x[:, 1] + m.r[:m.n]).max())
            want = float(np.clip((goal - now) * 7, 30, 820))
            self.up += float(np.clip(want - self.up, -4000 * dt, 2600 * dt))
            c = x.mean(0)
            a = math.atan2(*(x[self.N - 1] - x[0])[::-1])
            a = (a + math.pi / 4) % (math.pi / 2) - math.pi / 4                        # the beam also turns it level
            d = x - c
            goal_v = np.stack([-1.2 * c[0] + 5 * a * d[:, 1], -self.up - 5 * a * d[:, 0]], 1)
            v += (goal_v - v) * min(1, 9 * dt) + (0, -G * dt)
            self.h = max(self.h, now / M)
            if now > goal - 5:
                self.state, self.since, self.up = "fall", 0.0, 0.0
                self.changed()
                self.notes.hit(self.t, 0, .5, self.progress())
        elif self.torn is None and self.since > max(1.0, math.sqrt(2 * self.plan[self.k] / 9.81) + .62):
            self.k = min(self.k + 1, len(self.plan) - 1)
            self.state, self.since = "lift", 0.0
        was = m.alive.copy()
        self.step(dt)
        gone = np.nonzero(was & ~m.alive)[0]
        for k in gone[:3]:
            self.crack(*m.x[m.link[k]].mean(0), hsv(self.hue, .5, 1), 34)
        if len(gone) and self.torn is None and self.whole() < .9:
            self.torn = self.t
            self.crack(*m.x[m.link[gone[0]]].mean(0), (255, 255, 255), 110)
        if self.torn is not None and self.t - self.torn > 1.1:
            self.finish()

    def sound(self, t, x, y, sp, i, j):
        if sp > 160:
            self.notes.hit(t, x, min(1.0, .3 + sp / 1100), self.progress())

    def progress(self):
        return min(1.0, self.k / max(1, len(self.plan) - 1))

    def number(self):
        return f"{self.h:.1f}"

    def draw(self, st, dt):
        m = self.m
        x = m.x[:m.n]
        if self.beam > .02:
            a, b = x[:, 0].min() - 8, x[:, 0].max() + 8
            poly(st, [(a + 40, -396), (b - 40, -396), (b, x[:, 1].max() + 9), (a, x[:, 1].max() + 9)], hsv(self.hue + .45, .6, .20) * self.beam)
        st.outline(self.box, hsv(self.hue + .45, .7, 1), 5)
        for k in range(1, 8):                                  # a metre scale on the wall
            lines(st, [(-396, 396 - k * M, -372 if k % 5 else -350, 396 - k * M)], (150, 150, 165), 4)
        liquid(st, x, m.v[:m.n], self.SP, hsv(self.hue, .95, .72), hsv(self.hue, .40, 1), 0)
        self.draw_fx(st)
        st.draw_flashes(dt)
