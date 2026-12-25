"""The 2D scene library: MACHINE + MACHINE / MATERIAL / SETTING, played in rounds. Real physics from matter.py.

An idea is "w|upper+lower|material|setting"; colours and the shape of the arena are only its dress and never make a new idea.
Every idea is shown in ONE video and never again (pro_make.py keeps the list)."""
import math

import cv2
import numpy as np

import style
from lab import Lab, hsv, lines, liquid, poly
from matter import BODY, GRAIN, G, WATER, Matter
from parts import MACHINES
from style import SHIFT, hsv_arr

PLANETS = [("MOON", 1.62), ("MARS", 3.71), ("EARTH", 9.81), ("JUPITER", 24.8)]
GRAV = ("gravity", PLANETS)
SPEED = ("speed", [("SLOW", .35), ("NORMAL", 1.0), ("FAST", 2.0), ("CRAZY", 3.4)])
count = lambda word, L: [(f"{n:,} {word}" + ("S" if n > 1 else ""), n) for n in L]                                    # noqa: E731
SOFT = ("softness", [("HARD", 1e-9), ("FIRM", 2e-6), ("SOFT", 9e-6), ("JELLY", 3e-5)])
# material: (words, {setting: levels})
THINGS = {
    "water": ("Water", dict([("amount", [("50 LITERS", 300), ("150 LITERS", 700), ("300 LITERS", 1300)]), ("thickness", [("WATER", .02), ("OIL", .25), ("SYRUP", .6), ("HONEY", .95)]), GRAV, SPEED])),
    "sand": ("Sand", dict([("number", count("GRAIN", [100, 500, 1800])), ("size", [("FINE SAND", 5.2), ("GRAVEL", 8.0), ("STONES", 13.0)]), ("grip", [("ICE", 0.0), ("WOOD", .3), ("RUBBER", 1.1)]), GRAV, SPEED])),
    "balls": ("Balls", dict([("number", count("BALL", [5, 40, 200])), ("size", [("TINY", 9.0), ("SMALL", 14.0), ("BIG", 24.0), ("GIANT", 40.0)]), GRAV, SPEED])),
    "jelly": ("Jelly", dict([SOFT, ("number", count("JELLY CUBE", [1, 5, 14])), ("size", [("SMALL", 4), ("BIG", 7), ("GIANT", 10)]), GRAV, SPEED])),
    "bricks": ("Bricks", dict([("number", count("BRICK", [1, 8, 40])), ("size", [("SMALL", 8.0), ("BIG", 13.0), ("GIANT", 20.0)]), GRAV, SPEED])),
    "noodles": ("Noodles", dict([("number", count("NOODLE", [1, 10, 40])), ("length", [("SHORT", 6), ("LONG", 16), ("SUPER LONG", 60)]), GRAV, SPEED])),
    "rings": ("Rubber rings", dict([("number", count("RING", [1, 8, 30])), SOFT, ("size", [("SMALL", 22.0), ("BIG", 38.0), ("GIANT", 62.0)]), GRAV, SPEED])),
    "glass": ("Glass", dict([("strength", [("THIN GLASS", 1.0), ("GLASS", 3.0), ("THICK GLASS", 9.0), ("STEEL", 1e6)]), ("number", count("PLATE", [1, 4, 12])), GRAV, SPEED])),
    "cloth": ("Cloth", dict([("strength", [("PAPER", .35), ("COTTON", 1.4), ("LEATHER", 6.0), ("STEEL NET", 1e6)]), ("size", [("SMALL", 7), ("BIG", 12), ("GIANT", 18)]), GRAV, SPEED])),
    "float": ("Balls in water", dict([("weight", [("WOOD", 300.0), ("ICE", 900.0), ("STONE", 2600.0), ("GOLD", 9000.0)]), ("number", count("BALL", [1, 10, 40])), SPEED])),
    "all": ("Five materials", dict([("material", [("WATER", "water"), ("SAND", "sand"), ("JELLY", "jelly"), ("GLASS", "glass"), ("NOODLES", "noodles")])])),
}
ARENAS = dict(box=[(-396, -396), (396, -396), (396, 396), (-396, 396)], circle=[(396 * math.cos(a), 396 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 48, endpoint=False)],
              octagon=[(396 * a, 396 * b) for a, b in ((-.42, -1), (.42, -1), (1, -.42), (1, .42), (.42, 1), (-.42, 1), (-1, .42), (-1, -.42))],
              shield=[(-396, -396), (396, -396), (396, 180), (180, 396), (-180, 396), (-396, 180)], bell=[(-250, -396), (250, -396), (396, -150), (396, 396), (-396, 396), (-396, -150)])
ROW = (-112, 118)
DOOR = 226                                                   # below this line a thing has made it


def ideas():
    return [f"w|{a}+{b}|{m}|{s}" for a in MACHINES for b in MACHINES if a != b for m, (_, q) in THINGS.items() for s in q]


def split(key):
    _, ab, m, s = key.split("|")
    return (*ab.split("+"), m, s)


def words(key):
    """-> what the scene is called, first and last level"""
    a, b, m, s = split(key)
    L = THINGS[m][1][s]
    return f"{THINGS[m][0]} vs {MACHINES[a][1]} and {MACHINES[b][1]}"


def ask(thing, setting):
    """the question on the screen"""
    t = {"balls": "balls", "bricks": "bricks", "noodles": "noodles", "rings": "rubber rings", "float": "balls"}.get(thing, THINGS[thing][0].lower())
    many = t[-1] == "s" and t != "glass"
    return {"gravity": f"What if {t} {'fall' if many else 'falls'} on Jupiter?", "speed": f"How fast is too fast for {t}?", "size": f"How big is too big for {'these machines' if many else 'this ' + t}?",
            "number": f"How many {dict(jelly='jelly cubes', glass='glass plates', sand='grains').get(thing, t)} can get through?", "softness": f"How soft must {t} be to get through?",
            "thickness": "Water, oil, syrup or honey: which is fastest?", "strength": f"How strong must {t} be to survive?", "length": "Do longer noodles get stuck?",
            "amount": "How much water gets through?", "grip": "Does slippery sand fall faster?", "weight": "Which balls sink and which ones swim?",
            "material": "Which material gets through first?"}[setting]


class World(Lab):
    skin = 5.0                                               # a machine may press this deep into soft things
    glow = .65

    def __init__(self, key, seed, seconds=34.0, lead=.5):
        self.key = key
        self.a, self.b, self.thing, self.setting = split(key)
        self.levels = THINGS[self.thing][1][self.setting]
        self.rule = ask(self.thing, self.setting)
        self.title = words(key)
        self.thumb = [q[0] for q in self.levels]
        self.shots, self.snap = {}, None                     # pictures for the thumbnail, taken by pro_make.render
        super().__init__(seed, seconds, lead)

    def setup(self):
        r = self.rng
        self.shape = str(r.choice(list(ARENAS)))
        self.arena = np.array(ARENAS[self.shape], float)
        self.flip = -1 if r.random() < .5 else 1
        self.phase = r.uniform(0, 6)
        self.size = {}                                       # small machines are drawn a little bigger
        for name in (self.a, self.b):
            w = max(np.abs(np.asarray(p, float)[:, 0]).max() for p, _ in MACHINES[name][0](0.0, 1.0))
            self.size[name] = 1.18 if w < 135 else 1.0 if w > 230 else 1.08
        self.limit = 90.0
        self.round_time = max(6.0, (self.climax + .0) / len(self.levels))
        self.k = -1
        self.curves = []                                     # share that has landed, per round and 1/4 second
        self.next_round()

    # ------------------------------------------------ one round
    def next_round(self):
        self.k += 1
        self.label, v = self.levels[self.k]
        s, self.u, self.now = self.setting, 0.0, self.thing
        self.fast, self.pct, self.landed_at = (v if s == "speed" else 1.0), 0, 0.0
        if self.thing == "all":
            self.now = v
        m = self.m = Matter(cap=2600, visc=v if s == "thickness" else .03, sub=10, iters=3, hit=90, bodyr=.7)
        if s == "gravity":
            m.g[:] = 0, v * 100
        m.walls(self.arena, closed=True)
        self.n_arena = len(m.seg)
        self.moving = [(m.walls(p, c), c) for p, c in self.shapes(0.0)]
        self.queue, self.items, self.cols, self.owner = [], [], [], []
        self.fill(v)
        self.span = min(.36 * self.round_time, 3.6)          # everything comes in during this time
        self.total = max(1, len(self.queue))
        self.sent = 0
        self.curves.append([])

    def shapes(self, u):
        out = []
        for name, y, q in ((self.a, ROW[0], 1), (self.b, ROW[1], -1)):
            for p, c in MACHINES[name][0](u + self.phase * (name not in ("trapdoor", "catapult")), self.fast):
                out.append((np.asarray(p, float) * (self.flip * q, 1) * self.size[name] + (0, y), c))
        return out

    def fill(self, v):
        """the list of things that will fall in, one after the other: (function, ...)"""
        r, s, t = self.rng, self.setting, self.now
        Q, h = self.queue, self.hue
        X = lambda w: float(r.uniform(-w, w))                                                                        # noqa: E731
        if t in ("water", "float"):
            n = v if s == "amount" else 900 if t == "water" else 700
            per = int(np.clip(n / 105, 3, 12))                # a closed stream, not single stripes
            for i in range(n // per):
                Q.append(("water", per))
        if t == "sand":
            n = v if s == "number" else 1100
            rad = v if s == "size" else 7.0
            n = min(n, int(5.0e5 * .35 / (3.2 * rad * rad)))
            per = int(np.clip(n / 130, 2, 9))
            for i in range(-(-n // per)):
                Q.append(("grains", min(per, n - per * i), rad, 1600, v if s == "grip" else .45, .10))
        if t in ("balls", "float"):
            n = v if s == "number" else 60 if t == "balls" else 12
            rad = v if s == "size" else 40.0 if n == 1 else 15.0 if t == "balls" else 21.0
            n = min(n, 220, int(1.6e5 / (3.2 * rad * rad)))
            L = [("grains", 1, rad * float(r.uniform(.85, 1.1)), v if s == "weight" else 700 if t == "float" else 1500, .35, .5) for _ in range(n)]
            if t == "float":
                for i, q in enumerate(L):
                    Q.insert(min(len(Q), int((i + 1) * len(Q) / (len(L) + 1))), q)
            else:
                Q += L
        if t == "jelly":
            n = v if s == "number" else 4 if s == "size" and v > 8 else 9
            for i in range(n):
                Q.append(("jelly", v if s == "size" else 7 if n < 5 else 6 if n < 10 else 5, v if s == "softness" else 9e-6, (h + i * .13) % 1))
        if t == "bricks":
            n = v if s == "number" else 24
            for i in range(n):
                Q.append(("brick", v if s == "size" else 17.0 if n == 1 else 9.0, (h + .02 * (i % 6)) % 1))
        if t == "noodles":
            n = v if s == "number" else 5 if s == "length" and v > 30 else 20
            for i in range(n):
                Q.append(("noodle", v if s == "length" else 16, (h + .05 * (i % 4)) % 1))
        if t == "rings":
            n = v if s == "number" else 8 if s == "size" else 20
            for i in range(n):
                Q.append(("ring", v if s == "size" else 36.0 if n < 12 else 26.0, v if s == "softness" else 5e-6, (h + i * .17) % 1))
        if t == "glass":
            n = v if s == "number" else 7
            for i in range(n):
                Q.append(("glass", v if s == "strength" else 2.2, (h + i * .08) % 1))
        if t == "cloth":
            for i in range(4 if s == "size" and v > 12 else 6):       # several sheets: one alone looks empty
                Q.append(("cloth", v if s == "size" else 12, v if s == "strength" else 2.0, (h + i * .13) % 1))
        self.x_of = X

    def room(self, x, y, w):
        m = self.m
        return not m.n or not ((np.abs(m.x[:m.n, 0] - x) < w + m.r[:m.n]) & (np.abs(m.x[:m.n, 1] - y) < w + m.r[:m.n])).any()

    def enter(self, q):
        """put one thing into the world -> False when there is no room yet"""
        m, r, top = self.m, self.rng, -388.0
        v0 = (0, 260 * math.sqrt(m.g[1] / G))
        if q[0] == "water":
            x = np.arange(q[1]) * m.sp - (q[1] - 1) * m.sp / 2 + r.uniform(-2, 2)
            if m.n and (m.x[:m.n, 1] < top + 6 + m.sp * .80).any():
                return False
            self.odd = -getattr(self, "odd", 1)
            i = m.add(np.stack([x + self.odd * m.sp / 4, top + 6 + r.uniform(-1, 7, q[1])], 1), m.sp / 2, WATER, v=(0, 1.5 * v0[1]))
            self.note(i, None)
        elif q[0] == "grains":
            _, n, rad, den, mu, spread = q
            if n > 1:
                x = (np.arange(n) - (n - 1) / 2) * 2.1 * rad + r.uniform(-.9, .9) * rad
            else:
                x = np.array([r.uniform(-110, 110) * min(1, 30 / rad)])
            if not self.room(0 if n > 1 else x[0], top + rad, (n * rad * 1.1 if n > 1 else rad)):
                return False
            i = m.add(np.stack([x, top + rad + (r.uniform(0, 1.2 * rad, n) if n > 1 else np.zeros(n))], 1), rad, GRAIN, density=den, mu=mu, v=v0)
            self.note(i, hsv_arr((self.hue + spread * r.random(n)) % 1, .85, 1.0))
        else:
            size = dict(jelly=lambda: q[1] * 7.5, brick=lambda: q[1] * 3, noodle=lambda: 30, ring=lambda: q[1] + 6, glass=lambda: 46, cloth=lambda: q[1] * 7)[q[0]]()
            x, y = r.uniform(-1, 1) * max(0, 125 - size), top + (size if q[0] != "cloth" else 20) + 4
            if not self.room(x, y, size if q[0] != "cloth" else 20):
                return False
            getattr(self, "add_" + q[0])(q, x, y, v0)
        return True

    def note(self, i, col):
        self.cols.append(col if col is not None else np.tile(hsv(self.hue), (len(i), 1)))

    def lattice(self, nx, ny, sp, x, y, a=0.0):
        g = np.stack(np.meshgrid(np.arange(nx) - (nx - 1) / 2, np.arange(ny) - (ny - 1) / 2), -1).reshape(-1, 2) * sp
        c, s = math.cos(a), math.sin(a)
        return g @ np.array([[c, s], [-s, c]]) + (x, y)

    def rim(self, nx, ny):
        ix = np.arange(nx * ny).reshape(ny, nx)
        return np.concatenate([ix[0], ix[1:, -1], ix[-1, -2::-1], ix[-2:0:-1, 0]])

    def grid_bonds(self, i, nx, ny, soft, force=np.inf, stretch=np.inf, cross=True):
        ix = i.reshape(ny, nx)
        P = [(ix[:, :-1], ix[:, 1:], 1), (ix[:-1], ix[1:], 1)]
        if cross:
            P += [(ix[:-1, :-1], ix[1:, 1:], 1.5), (ix[1:, :-1], ix[:-1, 1:], 1.5)]
        for a, b, k in P:
            f = force if np.isinf(force) else force * self.rng.uniform(.6, 1.4, a.size)
            self.m.bond(a.ravel(), b.ravel(), soft * k, f, stretch)

    def add_jelly(self, q, x, y, v):
        n, sp = q[1], 14.0
        i = self.m.add(self.lattice(n, n, sp, x, y, self.rng.uniform(-.3, .3)), sp / 2, BODY, density=1000, mu=.4, v=v, body=self.m.new_body())
        self.grid_bonds(i, n, n, q[2])
        self.note(i, np.tile(hsv(q[3]), (len(i), 1)))
        self.items.append(("soft", i[self.rim(n, n)], hsv(q[3], .8, 1), sp / 2))

    def add_brick(self, q, x, y, v):
        rad = q[1]
        i = self.m.add(self.lattice(3, 2, 2 * rad, x, y, self.rng.uniform(-1, 1)), rad, BODY, density=2000, mu=.5, v=v, body=self.m.new_body())
        a, b = np.triu_indices(6, 1)
        self.m.bond(i[a], i[b], 1e-9)
        self.note(i, np.tile(hsv(q[2]), (6, 1)))
        self.items.append(("soft", i[self.rim(3, 2)], hsv(q[2], .8, 1), rad))

    def add_noodle(self, q, x, y, v):
        n, sp = q[1], 11.0
        c = np.arange(n) % 10
        row = np.arange(n) // 10
        p = np.stack([np.where(row % 2, 9 - c, c) * sp * .62 - 30 + x, y - 24 + row * 6.0], 1) if n > 16 else np.stack([x + (np.arange(n) - n / 2) * sp * .55, y + 14 * np.sin(np.arange(n) * .9)], 1)
        i = self.m.add(p, 5.6, BODY, density=900, mu=.25, v=v, body=self.m.new_body())
        self.m.bond(i[:-1], i[1:], 1e-9)
        self.m.rest[-(n - 1):] = sp * .92
        self.note(i, np.tile(hsv(q[2], .6, 1), (n, 1)))
        self.items.append(("line", i, hsv(q[2], .55, 1), 5.6))

    def add_ring(self, q, x, y, v):
        R = q[1]
        n = max(10, int(2 * math.pi * R / 11))
        a = np.arange(n) * 2 * math.pi / n
        i = self.m.add(np.stack([np.cos(a), np.sin(a)], 1) * R + (x, y), 5.8, BODY, density=1100, mu=.4, v=v, body=self.m.new_body())
        self.m.bond(i, np.roll(i, 1), 1e-9)
        self.m.bond(i, np.roll(i, 2), q[2])
        self.m.bond(i[:n // 2], i[n // 2:2 * (n // 2)], q[2] * 8)
        self.note(i, np.tile(hsv(q[3]), (n, 1)))
        self.items.append(("loop", i, hsv(q[3], .8, 1), 5.8))

    def add_glass(self, q, x, y, v):
        nx, ny, sp = 8, 4, 11.0
        i = self.m.add(self.lattice(nx, ny, sp, x, y, self.rng.uniform(-.7, .7)), sp / 2, BODY, density=2500, mu=.3, v=v, body=-1)
        k = len(self.m.rest)
        self.grid_bonds(i, nx, ny, 1e-9, q[1] * 9000)
        self.note(i, np.tile(hsv(q[2], .45, 1), (len(i), 1)))
        self.items.append(("glass", i.reshape(ny, nx), hsv(q[2], .45, 1), k))

    def add_cloth(self, q, x, y, v):
        n, sp = q[1], 14.0
        i = self.m.add(self.lattice(n, 5 if n < 10 else 7, sp, 0, y + 30), 5.0, BODY, density=500, mu=.4, v=v, body=-1)
        k = len(self.m.rest)
        self.grid_bonds(i, n, len(i) // n, 1e-8, q[2] * 1500, np.inf, cross=False)
        self.note(i, np.tile(hsv(q[3], .7, 1), (len(i), 1)))
        self.items.append(("cloth", i, hsv(q[3], .7, 1), (k, len(self.m.rest))))

    # ------------------------------------------------ running
    def update(self, dt):
        if not self.live and self.t - self.done_at > .5:
            return
        m, old = self.m, self.m.broken
        self.u += dt
        want = min(self.total, 1 + int(self.total * self.u / self.span))
        while self.queue and self.sent < want and self.enter(self.queue[0]):
            self.queue.pop(0)
            self.sent += 1
        for (k, c), (p, _) in zip(self.moving, self.shapes(self.u)):
            s = np.hstack([p[:-1], p[1:]])
            if c:
                s = np.vstack([s, np.hstack([p[-1], p[0]])])
            m.segv[k] = (s - m.seg[k]) / dt
        self.step(dt)
        if m.broken > old and m.broken // 40 != old // 40:
            gone = np.nonzero(~m.alive)[0]
            self.crack(*m.x[m.link[gone[-1]]].mean(0), (255, 255, 255), 30)
        y = m.x[:m.n, 1]
        share = self.sent / self.total * float((y > DOOR).mean()) if m.n else 0.0
        pct = max(self.pct, min(100, int(round(100 * share / .97))))
        if pct != self.pct:
            self.pct, self.landed_at = pct, self.u
            self.changed()
        if len(self.curves[-1]) < self.u * 4:
            self.curves[-1].append(share)
        n = len(self.levels)
        if self.live and m.n and self.u > .15 * self.round_time:       # thumbnail: the moment with the most things in the machines
            much = int(((y > -300) & (y < DOOR)).sum())
            if much > 1.15 * self.shots.get(self.k, 0):
                self.snap = self.k
                self.shots[self.k] = much
        n_ = .5 * self.round_time
        over = self.u > self.round_time or pct >= 100 and self.u - self.landed_at > .7 or not self.queue and self.u > max(4.5, n_) and self.u - self.landed_at > 1.5
        if over and self.live:
            self.notes.hit(self.t, 0, 1.0, self.k / n, big=True)
            self.changed()
            if self.k + 1 == n:
                self.finish()
            else:
                self.next_round()

    def dull(self):
        """0 = the rounds end in different ways"""
        n = max(map(len, self.curves))
        A = np.array([c + [c[-1]] * (n - len(c)) if c else [0] * n for c in self.curves])
        d = np.abs(A[1:] - A[:-1]).max(1) if len(A) > 1 else np.zeros(1)
        return 60.0 if A.max() < .25 or np.abs(A[0] - A[-1]).max() < .10 or len(d) and np.median(d) < .05 else 0.0

    def audit(self):
        m = self.m
        if m.n:
            self.outside = max(self.outside, int(((np.abs(m.x[:m.n]) + m.r[:m.n, None]).max(1) > 408).sum()) * 50)

    def sound(self, t, x, y, sp, i, j):
        if sp > 170:
            self.notes.hit(t, x, min(1.0, .2 + sp / 1200), self.progress())

    def progress(self):
        return min(1.0, (self.k + min(1.0, self.u / self.round_time)) / len(self.levels))

    def number(self):
        return f"{self.pct}%"

    # ------------------------------------------------ picture
    def draw(self, st, dt):
        m, S = self.m, style.S
        st.outline(self.arena, hsv(self.hue + .5, .7, 1), 5)
        st.calm = .25
        x = m.x[:m.n]
        w = m.kind[:m.n] == WATER
        if w.any():
            thick = self.setting == "thickness"
            h = .58 if not thick else .58 - .15 * self.k
            liquid(st, x[w], m.v[:m.n][w], m.sp, hsv(h, .95, .85), hsv(h - .06, .6, 1), .6 if not thick or self.k == 0 else 0)
        g = m.kind[:m.n] == GRAIN
        if g.any():
            st.balls(x[g], m.r[:m.n][g], np.concatenate(self.cols)[g], .35)
            st.calm = .25
        for what, i, col, e in self.items:
            if what == "soft":
                p = x[i]
                c = p.mean(0)
                d = p - c
                poly(st, p + d / (np.linalg.norm(d, axis=1)[:, None] + 1e-6) * e, col * .42, col, 4)
            elif what in ("line", "loop"):
                p = [st.Ps(x[i])]
                cv2.polylines(st.img, p, what == "loop", style._bgr(col), max(1, int(round(1.8 * e * S))), cv2.LINE_AA, SHIFT)
                cv2.polylines(st.img, p, what == "loop", style._bgr(col * .4 + 140), max(1, int(round(.45 * e * S))), cv2.LINE_AA, SHIFT)
            elif what == "cloth":
                L = m.link[e[0]:e[1]][m.alive[e[0]:e[1]]]
                for a, b in L:
                    cv2.line(st.img, st.P(x[a]), st.P(x[b]), style._bgr(col), max(1, int(round(4.5 * S))), cv2.LINE_AA, SHIFT)
            elif what == "glass":
                ny, nx = i.shape
                n = (nx - 1) * ny
                hor = m.alive[e:e + n].reshape(ny, nx - 1)
                ver = m.alive[e + n:e + n + nx * (ny - 1)].reshape(ny - 1, nx)
                full = hor[:-1] & hor[1:] & ver[:, :-1] & ver[:, 1:]
                used = np.zeros(i.shape, bool)
                for a, b in np.argwhere(full):
                    q = x[[i[a, b], i[a, b + 1], i[a + 1, b + 1], i[a + 1, b]]]
                    c = q.mean(0)
                    poly(st, c + (q - c) * 1.25, col * .75)
                    used[a:a + 2, b:b + 2] = True
                for j in i[~used]:
                    p, z = x[j], j * 1.7
                    poly(st, [p + 6.2 * np.array((math.cos(z + q), math.sin(z + q))) for q in (0, 2.2, 4.1)], col)
        c1, c2 = hsv(self.hue + .33, .55, 1), hsv(self.hue + .75, .6, 1)
        half = len(MACHINES[self.a][0](0.0, 1.0))
        for n, (k, closed) in enumerate(self.moving):
            s = m.seg[k]
            col = c1 if n < half else c2
            if closed:
                poly(st, s[:, :2], col * .22, col, 6)
            else:
                cv2.polylines(st.img, [st.Ps(np.vstack([s[:, :2], s[-1:, 2:]]))], False, style._bgr(col), max(1, int(round(8 * S))), cv2.LINE_AA, SHIFT)
        self.draw_fx(st)
        st.draw_flashes(dt)
