"""Story simulations: a character, a danger, a rising number and an ending you want to see.

A story is written as a key   st|template|part|part|...   e.g.  st|chase|shark|fish|faster
Every template lists all its variants; the memory (mixer.Memory) makes sure that a variant is never shown twice.
"""
import math

import cv2
import numpy as np

import cast
import props
import things
from draw import hsv, hsv_arr
from fillers import PALETTES, Fill
from pile import Disc, Pile, Vessel
from scenes import Sim

# ------------------------------------------------------------------ actors: everything from cast.py and things.py
MAT = {"gem": "glass", "bubble": "bubble", "coin": "metal", "snowflake": "glass", "dice": "wood", "button": "wood", "egg": "wood",
       "cookie": "wood", "candy": "glass", "football": "rubber", "tennis": "rubber", "ball": "rubber", "balloon": "bubble",
       "planet": "stone", "pumpkin": "wood", "melon": "wood", "orange": "rubber", "eye": "rubber", "star": "glass"}


def word(n, k=1):
    """name of an actor: word("fish") = goldfish, word("mouse", 2) = mice"""
    q = cast.CAST.get(n) or things.OBJECTS[n]
    return q[0] if k == 1 else q[1]


OWN = {"ball": (255, 60, 80), "button": (70, 150, 255), "dice": (170, 90, 255), "star": (255, 215, 50), "heart": (255, 50, 110), "donut": (255, 120, 190),
       "gem": (60, 225, 235), "flower": (255, 110, 200), "bubble": (90, 200, 255), "balloon": (255, 70, 70), "eye": (70, 170, 255), "planet": (230, 140, 70),
       "candy": (255, 70, 120), "virus": (120, 230, 70)}


def color(n, alt=None):
    q = cast.CAST.get(n) or things.OBJECTS[n]
    return q[2] or alt or OWN.get(n, (255, 70, 90))


def material(n):
    return cast.CAST[n][3] if n in cast.CAST else MAT.get(n, "soft")


_S = {}


def actor(name, size, angle=0.0, flip=False, col=None):
    size = max(6, int(size))
    if size > 60:
        size = size // 6 * 6
    q = int(round(angle / (2 * math.pi) * 48)) % 48
    key = (name, size, q, flip, col)
    if key not in _S:
        if len(_S) > 900:
            _S.clear()
        im = cast.paint(size, name, col) if name in cast.CAST else things.obj(size, name, col or color(name))
        if flip:
            im = np.ascontiguousarray(im[:, ::-1])
        _S[key] = props.spin(im, q * 2 * math.pi / 48) if q else im
    return _S[key]


def a_(n):
    w = word(n)
    return ("an " if w[0].lower() in "aeiou" else "a ") + w


def unit(v):
    return v / (np.linalg.norm(v) + 1e-9)


class Story(Sim):
    glow_gain = 0.30
    star = True                                                # good for title + thumbnail
    mat = None

    def __init__(self, key, seed):
        self.key = key
        self.p = key.split("|")[2:]
        self.shake = 0.0
        super().__init__(seed)
        self.thumb = self.thumb or "WOW"

    def frame(self, dt):
        self.substeps = max(1, round(dt * 120))                # same physics for 30 and 60 fps
        self.shake = max(0.0, self.shake - dt * 2.2 * (0.3 + self.shake))
        super().frame(dt)

    def put(self, cv, name, p, r, angle=0.0, flip=False, col=None):
        cv.sprite(actor(name, 2 * r * cv.L.s, angle, flip, col), p)

    def boom(self, p, col, n=40, speed=560, r=6, gain=0.7, kind="boom", shake=0.5):
        self.fx.burst(p, col, n=n, speed=speed, r=r, life=0.8, rng=self.rng, spread=8)
        if kind:
            self.sound(kind, float(p[0]), gain)
        self.shake = max(self.shake, shake)

    def ring(self, cv, R=395, col=None, w=7):
        c = col or self.accent
        cv.circle((0, 0), R + 5, tuple(int(v * .3) for v in c), 16)
        cv.circle((0, 0), R + 4, c, w)


# ====================================================================== 1. the chase: every miss makes the hunter ...
class Chase(Story):
    """st|chase|hunter|prey|twist"""
    emoji = "😱"
    PAIRS = [("shark", "fish"), ("cat", "mouse"), ("dragon", "penguin"), ("monster", "ghost"), ("bee", "flower"), ("car", "duck"),
             ("rocket", "ufo"), ("frog", "bee"), ("robot", "cat"), ("virus", "smiley"), ("penguin", "fish"), ("crab", "duck"),
             ("shark", "penguin"), ("dragon", "house"), ("elephant", "mouse"), ("anvil", "egg"), ("ghost", "pumpkin"), ("cat", "fish"),
             ("mouse", "cheese"), ("football", "gem"), ("tnt", "gift"), ("sun", "snowman"), ("moon", "earth"), ("eye", "cookie")]
    TWIST = {"faster": "*FASTER*", "bigger": "*BIGGER*", "more": "*DOUBLE*"}

    @classmethod
    def variants(cls):
        ok = [(a, b) for a, b in cls.PAIRS if all(x in cast.CAST or x in things.OBJECTS for x in (a, b))]
        return [(a, b, t) for a, b in ok for t in cls.TWIST]

    def setup(self):
        r = self.rng
        self.h, self.y, self.tw = self.p
        self.trk.material("soft")
        self.goal = int(r.integers(14, 19)) if self.tw != "more" else int(r.integers(18, 25))
        self.caught = r.random() < 0.45
        verb = {"faster": f"makes the {word(self.h)} *FASTER*", "bigger": f"makes the {word(self.h)} *BIGGER*",
                "more": f"adds *ANOTHER* {word(self.h)}"}[self.tw]
        self.hook = f"Every miss {verb}\nCan the {word(self.y)} *SURVIVE*?"
        self.prey, self.pv = np.array([0.0, 120.0]), np.zeros(2)
        self.H = [dict(x=np.array([-250.0, -200.0]), v=np.zeros(2), st="aim", t=0.9, u=np.array([1.0, 0.4]), miss=False)]
        self.n, self.pr, self.hr = 0, 50.0, 78.0
        self.bub = r.uniform(-380, 380, (26, 2))
        self.last_hop = -1.0
        self.text = None
        self.max_t = 40
        self.hcol = color(self.h)
        self.gone = False

    def speed(self):
        return 560 + (85 if self.tw == "faster" else 22) * self.n

    def update(self, dt):
        r = self.rng
        self.bub[:, 1] -= 26 * dt
        self.bub[self.bub[:, 1] < -390, 1] += 780
        if self.gone:
            return
        near = None
        for h in self.H:
            d = self.prey - h["x"]
            if h["st"] == "aim":
                h["t"] -= dt
                h["u"] = unit(h["u"] + (unit(d) - h["u"]) * min(1, 9 * dt))
                h["v"] *= 1 - 5 * dt
                if h["t"] <= 0 and self.live:
                    h["st"], h["u"], h["miss"] = "dash", unit(d + self.pv * 0.12), False
                    h["v"] = h["u"] * self.speed() * r.uniform(.92, 1.08)
                    self.sound("whoosh", float(h["x"][0]), 0.5)
            else:
                if np.linalg.norm(d) < 190 + 0.10 * self.speed() and d @ h["v"] > 0 and near is None:
                    near = h
                if not h["miss"] and d @ h["v"] < 0 and np.linalg.norm(d) > self.hr:
                    h["miss"] = True
                    self.n += 1
                    self.text = [self.t, self.prey.copy()]
                    self.note(self.prey[0], 0.9, self.trk.mel.level(self.n / self.goal))
                    self.fx.burst(self.prey, (255, 255, 255), n=12, speed=260, r=3, life=.4, rng=r)
                    if self.tw == "bigger":
                        self.hr = min(150, self.hr + 6.5)
                    if self.tw == "more" and self.n % 4 == 0 and len(self.H) < 5:
                        a = r.uniform(0, 6.28)
                        self.H.append(dict(x=330 * np.array([math.cos(a), math.sin(a)]), v=np.zeros(2), st="aim", t=.6, u=np.array([1., 0.]), miss=False))
                        self.sound("zap", 0, 0.4)
            h["x"] = h["x"] + h["v"] * dt
            q = np.linalg.norm(h["x"])
            if q > 392 - self.hr * 0.8:
                h["x"] *= (392 - self.hr * 0.8) / q
                if h["st"] == "dash":
                    self.boom(h["x"] * 1.1, self.hcol, n=10, speed=300, r=4, gain=.35, kind="thud", shake=.22)
                h["st"], h["t"], h["v"] = "aim", max(0.22, 0.75 - 0.03 * self.n) * r.uniform(.8, 1.3), h["v"] * 0
        # the prey swims around and jumps sideways in the last moment
        end = self.n >= self.goal
        if near is not None and self.t - self.last_hop > 0.22:
            if not (end and self.caught):
                w = np.array([-near["v"][1], near["v"][0]]) / (np.linalg.norm(near["v"]) + 1e-6)
                w = w if w @ (self.prey - near["x"]) > 0 else -w
                if (self.prey + w * 170) @ (self.prey + w * 170) > 330 ** 2:
                    w = -w if np.linalg.norm(self.prey - w * 170) < 330 else unit(-self.prey)
                self.pv = w * (560 + 0.45 * self.speed() + 1.2 * self.hr)
                self.last_hop = self.t
                self.note(self.prey[0], 0.45)
        a = self.t * 1.3
        tgt = 210 * np.array([math.cos(a), math.sin(a * 1.4)])
        self.pv += ((tgt - self.prey) * 2.2 - self.pv * 3.4) * dt
        self.prey = self.prey + self.pv * dt
        q = np.linalg.norm(self.prey)
        if q > 345:
            self.prey *= 345 / q
        for h in self.H:
            d = self.prey - h["x"]
            q = np.linalg.norm(d)
            lim = self.hr * 0.72 + self.pr * 0.6
            if q < lim and self.live:
                if end and self.caught:
                    self.gone = True
                    self.sound("chomp", self.prey[0], 1)
                    self.boom(self.prey, color(self.y), n=70, gain=.6)
                    self.finish(f"*{self.n}* MISSES - THEN...")
                    h["v"] *= 0
                    return
                self.prey = h["x"] + d / (q + 1e-6) * lim
        if end and not self.caught and self.live:
            self.finish(f"THE {word(self.y).upper()} *ESCAPED!*")
            for h in self.H:
                h["v"] *= 0.2

    def draw(self, cv):
        cv.circle((0, 0), 396, (8, 22, 40))
        for x in self.bub:
            if x @ x < 370 ** 2:
                cv.circle(x, 3 + abs(x[0]) % 5, (30, 70, 104), 2)
        self.ring(cv)
        for h in self.H:
            if h["st"] == "dash":
                for k in range(1, 6):
                    cv.circle(h["x"] - h["v"] * 0.02 * k, self.hr * (.75 - .11 * k), tuple(int(v * (.5 - .08 * k)) for v in self.hcol))
            elif self.live:
                k = max(0.0, 1 - h["t"] / .5)
                cv.line(h["x"], h["x"] + h["u"] * (80 + 160 * k), (255, int(120 * (1 - k)), 60), 3)
        if not self.gone:
            self.put(cv, self.y, self.prey, self.pr, 0.3 * math.sin(self.t * 9), self.pv[0] < 0)
        for h in self.H:
            f = h["u"][0] < 0
            ang = math.atan2(h["u"][1], abs(h["u"][0])) * (-1 if f else 1)
            self.put(cv, self.h, h["x"], self.hr, float(np.clip(ang, -.9, .9)), f)
        if self.text and self.t - self.text[0] < .6:
            k = (self.t - self.text[0]) / .6
            cv.label("MISS!", self.text[1] - [0, 60 + 40 * k], 40, (255, 240, 120))

    def counter(self):
        return f"Misses\n*{self.n}*" + (f"\nSpeed: {self.speed() / 560:.1f}x" if self.tw == "faster" else f"\nHunters: {len(self.H)}" if self.tw == "more" else "")

    def thumb_ready(self):
        return self.n >= self.goal - 3 and any(h["st"] == "dash" for h in self.H)

    def thumb_words(self):
        return "MISS 1", f"MISS {self.n}"

    def info(self):
        self.headline = f"The {word(self.y).title()} Dodges {a_(self.h).title()} {self.n} Times"
        return super().info()


# ====================================================================== 2. mission: destroy them all, but every bounce doubles them
class Mission(Story):
    """st|mission|weapon|enemy"""
    emoji = "💥"
    WEAPON = {"crystal": ("CRYSTAL GUN", (190, 110, 255)), "fire": ("FLAMETHROWER", (255, 120, 30)), "ice": ("ICE CANNON", (120, 220, 255)),
              "bolt": ("LIGHTNING", (255, 240, 90)), "water": ("WATER CANNON", (60, 150, 255)), "laser": ("LASER", (255, 50, 80))}
    ENEMY = ["ball", "virus", "ghost", "bee", "bubble", "smiley", "eye", "frog", "chick", "mushroom", "pumpkin", "cat", "duck", "crab", "fish", "balloon", "snowflake", "mouse"]

    @classmethod
    def variants(cls):
        return [(w, e) for w in cls.WEAPON for e in cls.ENEMY]

    def setup(self):
        r = self.rng
        self.w, self.o = self.p
        self.name, self.wc = self.WEAPON[self.w]
        self.accent = self.wc
        self.ecol = color(self.o, (90, 255, 50) if self.w != "bolt" else (255, 80, 200))
        self.trk.material(material(self.o) if self.o != "ball" else "rubber")
        self.hook = str(r.choice([f"Mission: destroy *EVERY* {word(self.o)}\nbut every bounce *DOUBLES* them", f"*{self.name}* vs {word(self.o, 2)}\nEvery bounce *DOUBLES* them"]))
        self.T = float(r.uniform(22, 27))
        self.peak = float(r.integers(260, 420))
        self.max_t = self.T + 9
        self.rad = 22.0
        self.x = np.array([[120.0, -180.0]])
        self.v = np.array([[260.0, 60.0]])
        self.cool = np.zeros(1)
        self.ang, self.shot, self.kills, self.lv, self.most = 0.0, 1.6, 0, 1, 1
        self.beam = None
        self.slow = 1.0

    def plan(self):
        u = self.t / self.T
        if u < .58:
            return 1 + self.peak ** min(1, u / .58)
        return max(1.0, self.peak * (1 - ((u - .58) / .42)) ** 1.5) if u < 1 else 0.0

    def update(self, dt):
        if not self.live:
            return
        r, n = self.rng, len(self.x)
        self.v[:, 1] += 190 * dt
        sp = np.hypot(*self.v.T)
        self.v *= np.where(sp < 260, 1 + 2 * dt, np.where(sp > 520, 1 - 2 * dt, 1))[:, None]
        self.x = self.x + self.v * dt
        self.cool -= dt
        q = np.hypot(*self.x.T)
        m = np.nonzero(q > 393 - self.rad)[0]
        if len(m):
            nn = self.x[m] / q[m, None]
            vn = (self.v[m] * nn).sum(1)
            out = vn > 0
            self.v[m[out]] -= 2 * vn[out, None] * nn[out]
            a = r.normal(0, .25, len(m))
            c, s = np.cos(a), np.sin(a)
            self.v[m] = np.stack([c * self.v[m, 0] - s * self.v[m, 1], s * self.v[m, 0] + c * self.v[m, 1]], 1)
            self.x[m] = nn * (392.5 - self.rad)
            self.note(float(self.x[m[0], 0]), 0.25 + 0.5 / (1 + n / 40))
            up = self.t < .62 * self.T
            d = m[out & (self.cool[m] <= 0)]
            room = int(self.plan() * 1.25 - n) + 1 if up else (1 if r.random() < .12 and self.t < .9 * self.T else 0)
            d = d[:max(0, room)]
            if len(d):
                if up and n < .7 * self.plan():
                    d = np.concatenate([d, r.permutation(np.nonzero(self.cool <= 0)[0])[:max(1, int(.35 * (self.plan() - n)))]])
                self.x = np.vstack([self.x, self.x[d] * .97])
                self.v = np.vstack([self.v, self.v[d] @ np.array([[.8, .6], [-.6, .8]])])
                self.cool[d] = .3
                self.cool = np.concatenate([self.cool, np.full(len(d), .3)])
        n = len(self.x)
        self.most = max(self.most, n)
        self.rad += (max(11.0, 23 - 1.95 * math.log(max(1, n))) - self.rad) * min(1, 3 * dt)
        # the gun: turns to where they are, fires, gets stronger
        self.lv = 1 + int(4.99 * min(1, self.t / self.T))
        last = n <= 1 and self.t > self.T * .7
        if n and self.live:
            j = int(np.argmin(np.hypot(*self.x.T) + 260 * np.abs((np.arctan2(self.x[:, 1], self.x[:, 0]) - self.ang + math.pi) % (2 * math.pi) - math.pi)))
            want = math.atan2(self.x[j, 1], self.x[j, 0])
            self.ang += ((want - self.ang + math.pi) % (2 * math.pi) - math.pi) * min(1, (4 + self.lv) * dt)
        self.shot -= dt
        if self.shot <= 0 and n:
            self.shot = (.62 - .08 * self.lv) if not last else .8
            u = np.array([math.cos(self.ang), math.sin(self.ang)])
            al, ac = self.x @ u, np.abs(self.x @ np.array([-u[1], u[0]]))
            hit = np.nonzero((al > 0) & (ac < 13 + 9 * self.lv + self.rad * .6))[0]
            if self.t < .58 * self.T:
                hit = hit[:max(0, min(len(hit), n - 2, int(.12 * n) + (n > 4)))] if n > .6 * self.plan() else hit[:0]
            elif last and self.t < self.T + 1.5:
                hit = hit[:0]                                    # the last one escapes a few times
            self.beam = [self.t, u.copy()]
            self.sound({"fire": "whoosh", "water": "splash", "ice": "glassbreak", "crystal": "clink"}.get(self.w, "zap"), 200 * u[0], .32)
            if len(hit):
                self.kills += len(hit)
                for k in hit[:10]:
                    self.fx.burst(self.x[k], self.ecol, n=7, speed=300, r=4, life=.45, rng=r)
                self.sound("pop", float(self.x[hit[0], 0]), .6)
                self.shake = max(self.shake, min(.5, .05 * len(hit)))
                keep = np.ones(n, bool)
                keep[hit] = False
                self.x, self.v, self.cool = self.x[keep], self.v[keep], self.cool[keep]
        if self.t > self.T and len(self.x) > 1 and r.random() < 12 * dt:         # clean up
            self.x, self.v, self.cool = self.x[1:], self.v[1:], self.cool[1:]
            self.kills += 1
        if not len(self.x):
            self.boom(np.zeros(2), self.wc, n=90, speed=800)
            self.finish(f"*{self.kills:,}* DESTROYED!")

    def timeout(self):
        self.kills += len(self.x)
        self.x, self.v, self.cool = self.x[:0], self.v[:0], self.cool[:0]
        self.finish(f"*{self.kills:,}* DESTROYED!")

    def draw(self, cv):
        cv.circle((0, 0), 396, (7, 6, 14))
        self.ring(cv, col=self.wc)
        cv.circle((0, 0), 383, tuple(int(v * .28) for v in self.wc), 2)
        u = np.array([math.cos(self.ang), math.sin(self.ang)])
        w = np.array([-u[1], u[0]])
        if self.beam and self.t - self.beam[0] < .28:
            k = 1 - (self.t - self.beam[0]) / .28
            b, bw = self.beam[1], np.array([-self.beam[1][1], self.beam[1][0]])
            th = (10 + 8 * self.lv) * k
            r = np.random.default_rng(int(self.t * 60))
            cv.line(b * 60, b * 388, tuple(int(c * .35 * k) for c in self.wc), th * 2.3)
            if self.w == "bolt":
                q = np.linspace(60, 388, 12)[:, None] * b + bw * np.r_[0, r.normal(0, 20, 10), 0][:, None]
                cv.poly(q, self.wc, th * .5, closed=False)
                cv.poly(q, (255, 255, 255), th * .2 + 1, closed=False)
            else:
                cv.line(b * 60, b * 388, tuple(int(c * k) for c in self.wc), th * .9)
                cv.line(b * 60, b * 388, (255, 255, 255), th * .3 + 1)
            P = b * r.uniform(60, 388, (46, 1)) + bw * r.normal(0, 8 + 5 * self.lv, (46, 1))
            cv.circles(P, r.uniform(2, 6, 46), np.array([self.wc, (255, 255, 255), (255, 230, 140)], np.uint8)[r.integers(0, 3, 46)])
        if len(self.x):
            R = self.rad * 1.12
            for k in range(len(self.x)):
                self.put(cv, self.o, self.x[k], R, .25 * math.sin(self.t * 5 + k), col=self.ecol)
        for s, l in ((-13, 66), (13, 66), (0, 88)):               # gun
            cv.poly([w * (s - 10), w * (s + 10), u * l * .7 + w * (s + 9), u * l + w * s, u * l * .7 + w * (s - 9)], tuple(int(v * (.55 if s else .9)) for v in self.wc), fill=True)
            cv.poly([w * (s - 10), w * (s + 10), u * l * .7 + w * (s + 9), u * l + w * s, u * l * .7 + w * (s - 9)], (255, 255, 255), 2)
        cv.circle((0, 0), 34, (20, 18, 32))
        cv.circle((0, 0), 34, (255, 214, 90), 5)
        cv.label(str(self.lv), (0, 0), 34)

    def counter(self):
        n = len(self.x)
        return f"{word(self.o, n).capitalize()}\n*{n:,}*\nGun level {self.lv}"

    def thumb_ready(self):
        return self.t > .57 * self.T and self.beam is not None and self.t - self.beam[0] < .05

    def thumb_words(self):
        return f"1 {word(self.o).upper()}", f"{self.most:,} {word(self.o, 2).upper()}"

    def info(self):
        self.headline = f"{self.name.title()} vs {self.kills:,} {word(self.o, 2).title()}"
        return super().info()


# ====================================================================== 3. dig through the wall to the prize
class Dig(Story):
    """st|dig|hero|block|prize"""
    emoji = "🧀"
    SET = [("mouse", "trap", "cheese"), ("penguin", "ice", "fish"), ("frog", "crate", "bee"), ("cat", "brick", "fish"), ("ball", "ice", "gem"),
           ("smiley", "gift", "cake"), ("duck", "crate", "earth"), ("robot", "tnt", "rocket"), ("bee", "brick", "flower"), ("ghost", "crate", "pumpkin"),
           ("chick", "egg", "house"), ("dragon", "brick", "coin"), ("crab", "ice", "burger"), ("monkey", "crate", "apple"), ("football", "brick", "star"),
           ("mouse", "brick", "pizza"), ("penguin", "gift", "icecream"), ("elephant", "crate", "apple"), ("virus", "tnt", "cat"), ("eye", "ice", "moon"),
           ("cookie", "crate", "cake"), ("anvil", "ice", "castle"), ("melon", "trap", "sun"), ("mouse", "crate", "burger"), ("cat", "gift", "mouse"),
           ("penguin", "brick", "snowman"), ("duck", "ice", "strawberry"), ("robot", "brick", "robot")]

    @classmethod
    def variants(cls):
        ok = [s for s in cls.SET if all(x in cast.CAST or x in things.OBJECTS for x in s)]
        return [(*s, w) for s in ok for w in ("short", "wide", "steel")]

    def setup(self):
        r = self.rng
        self.h, self.b, self.g, self.mode = self.p
        self.nx, self.ny = {"short": (9, 7), "wide": (12, 8), "steel": (10, 7)}[self.mode]
        self.s = 770 / self.nx
        self.sh = min(self.s, 430 / self.ny)
        ix, iy = np.meshgrid(np.arange(self.nx), np.arange(self.ny))
        self.c = np.stack([-385 + (ix.ravel() + .5) * self.s, -110 + (iy.ravel() + .5) * self.sh], 1)
        self.row = iy.ravel()
        self.hp = np.ones(len(self.c), int)
        if self.mode == "steel":
            self.hp[r.random(len(self.c)) < .34] = 3
        self.N = len(self.c)
        self.hit_t = np.full(self.N, -9.0)
        self.R = min(36.0, .48 * self.s)
        self.x, self.v = np.array([r.uniform(-200, 200), -330.0]), np.array([r.choice([-1, 1]) * 260.0, 0.0])
        self.goal = np.array([r.uniform(-280, 280), 355.0])
        self.hook = f"*{self.N}* {word(self.b, 2)}\nbetween the {word(self.h)} and the *{word(self.g).upper()}*"
        self.trk.material(material(self.b))
        self.max_t = 36
        self.spin = 0.0

    def update(self, dt):
        if not self.live:
            return
        r, al = self.rng, self.hp > 0
        self.v[1] += 900 * dt
        self.x = self.x + self.v * dt
        self.spin += self.v[0] / self.R * dt * .6
        for s in (-1, 1):
            if s * self.x[0] > 385 - self.R:
                self.x[0] = s * (385 - self.R)
                self.v[0] = -s * abs(self.v[0])
                self.note(self.x[0], .35)
        if self.x[1] < -385 + self.R:
            self.x[1], self.v[1] = -385 + self.R, abs(self.v[1])
        d = np.abs(self.x - self.c) - [self.s / 2, self.sh / 2]
        q = np.hypot(*np.maximum(d, 0).T)
        m = np.nonzero(al & (q < self.R))[0]
        if len(m):
            k = int(m[np.argmin(q[m])])
            e = self.x - self.c[k]
            n = np.array([0.0, math.copysign(1, e[1])]) if d[k, 1] > d[k, 0] else np.array([math.copysign(1, e[0]), 0.0])
            vn = self.v @ n
            if vn < 0:
                self.v = self.v - 1.0 * vn * n
                late = self.t > 20
                pw = r.uniform(230, 520) if not late else r.uniform(120, 240)
                self.v = self.v + n * pw
                self.v[0] = np.clip(self.v[0] + r.normal(0, 170), -430, 430) if not late else self.v[0] * .5 + (self.goal[0] - self.x[0]) * .8
                self.hp[k] -= 1
                self.hit_t[k] = self.t
                left = int((self.hp > 0).sum())
                self.note(self.c[k, 0], .85, self.trk.mel.level(1 - left / self.N))
                self.sound({"trap": "snap", "ice": "glassbreak", "tnt": "boom", "gift": "pop"}.get(self.b, "wood"), self.c[k, 0], .55)
                self.shake = max(self.shake, .3 if self.b != "tnt" else .6)
                if self.hp[k] <= 0:
                    self.fx.burst(self.c[k], color(self.b), n=16, speed=380, r=6, life=.7, rng=r, spread=self.s * .25)
                if self.b == "tnt" and self.hp[k] <= 0:          # the neighbours explode too
                    z = np.nonzero((self.hp > 0) & (np.hypot(*(self.c - self.c[k]).T) < self.s * 1.1))[0]
                    for j in z[:2]:
                        self.hp[j] = 0
                        self.fx.burst(self.c[j], color(self.b), n=12, speed=420, r=6, life=.7, rng=r)
            self.x = self.x + n * (self.R - q[k]) * .6
        if self.x[1] > 385 - self.R:
            self.x[1], self.v[1] = 385 - self.R, -abs(self.v[1]) * .5
            self.v[0] = math.copysign(300, self.goal[0] - self.x[0])
            self.note(self.x[0], .4)
        if np.hypot(*(self.x - self.goal)) < self.R + 34:
            self.sound("chomp", self.x[0], .9)
            self.boom(self.goal, color(self.g), n=60, kind=None, shake=.4)
            self.finish(f"*{int((self.hp <= 0).sum())}* SMASHED - GOT IT!")

    def timeout(self):
        self.x = self.goal.copy()
        self.finish(f"*{int((self.hp <= 0).sum())}* SMASHED!")

    def draw(self, cv):
        cv.rect(-390, -390, 390, 390, (9, 10, 18))
        for k in range(self.N):
            if self.hp[k] > 0:
                w = max(0.0, 1 - (self.t - self.hit_t[k]) / .2)
                p = self.c[k] + [4 * w * math.sin(self.t * 90), 5 * w]
                im = actor(self.b, int(2 * .5 * max(self.s, self.sh) * cv.L.s * .97))
                h = int(self.sh * cv.L.s * .95)
                if im.shape[0] > h * 1.15 and self.b != "trap":
                    key = ("blk", self.b, im.shape[0], h)
                    if key not in _S:
                        _S[key] = cv2.resize(im, (im.shape[1], h), interpolation=cv2.INTER_AREA)
                    im = _S[key]
                cv.sprite(im, p)
                if self.hp[k] > 1:
                    cv.rect(p[0] - self.s * .47, p[1] - self.sh * .46, p[0] + self.s * .47, p[1] + self.sh * .46, (205, 212, 228), 6)
                    cv.label(str(self.hp[k]), p, 26)
        if self.live or not self.done_at:
            self.put(cv, self.g, self.goal, 36 + 3 * math.sin(self.t * 6))
        self.put(cv, self.h, self.x, self.R * 1.15, .35 * math.sin(self.spin), self.v[0] < 0)
        cv.rect(-391, -391, 391, 391, self.accent, 7)

    def counter(self):
        return f"{word(self.b, 2).capitalize()} left\n*{int((self.hp > 0).sum())}*"

    def thumb_ready(self):
        return bool((self.hp <= 0).mean() > .45)

    def thumb_words(self):
        return f"{self.N} {word(self.b, 2).upper()}", "GOT IT!"

    def info(self):
        self.headline = f"{self.N} {word(self.b, 2).title()} Between {a_(self.h).title()} And The {word(self.g).title()}"
        return super().info()


# ====================================================================== 4. one thing cut into thousands of pieces
class Slice(Story):
    """st|slice|thing|tool"""
    emoji = "🔪"
    THINGS = ["gem", "melon", "orange", "pizza", "donut", "cookie", "cake", "burger", "cheese", "strawberry", "apple", "coin", "earth", "moon", "egg",
              "pumpkin", "candy", "football", "castle", "doll", "icecream", "heart", "car", "robot"]
    TOOL = {"laser": ("LASER", (255, 50, 90)), "sword": ("LIGHTSABER", (80, 255, 120)), "knife": ("KNIFE", (225, 232, 245)), "wire": ("HOT WIRE", (255, 150, 40))}

    @classmethod
    def variants(cls):
        return [(a, b) for a in cls.THINGS for b in cls.TOOL]

    def setup(self):
        r = self.rng
        self.o, self.tool = self.p
        self.tname, self.tc = self.TOOL[self.tool]
        self.accent = self.tc if self.tool != "knife" else (255, 214, 40)
        self.trk.material(material(self.o))
        self.levels = int(r.integers(12, 15))
        self.col = color(self.o, hsv(self.hue, .75, 1))
        self.tex = (cast.paint(900, self.o) if self.o in cast.CAST else things.obj(900, self.o, self.col)) if self.o != "gem" else props.gem(900, self.col, 6)
        self.tex = np.ascontiguousarray(self.tex)
        # rectangles in texture pixels: x0, y0, x1, y1 ; every cut halves all of them
        al = np.nonzero(self.tex[..., 3] > 40)
        self.Q = np.array([[al[1].min(), al[0].min(), al[1].max() + 1, al[0].max() + 1]], float)
        self.lv, self.next, self.cutting = 0, 1.1, None
        self.hook = f"Every *{self.tname}* cut halves every piece\nHow many pieces from *1* {word(self.o)}?"
        self.max_t = 40
        self.pic = None
        self.fall = None
        self.n = 1

    def count(self):
        a = self.tex[..., 3]
        c = np.round((self.Q[:, :2] + self.Q[:, 2:]) / 2).astype(int)
        return int((a[np.clip(c[:, 1], 0, 899), np.clip(c[:, 0], 0, 899)] > 40).sum()) if self.lv > 3 else len(self.Q)

    def cut(self):
        q, r = self.Q, self.rng
        w, h = q[:, 2] - q[:, 0], q[:, 3] - q[:, 1]
        f = r.uniform(.42, .58, len(q))
        vert = w > h
        a, b = q.copy(), q.copy()
        mx, my = q[:, 0] + w * f, q[:, 1] + h * f
        a[vert, 2], b[vert, 0] = mx[vert], mx[vert]
        a[~vert, 3], b[~vert, 1] = my[~vert], my[~vert]
        self.Q = np.vstack([a, b])
        self.lv += 1
        self.n = self.count()
        self.pic = None

    def update(self, dt):
        if self.fall is not None:                                # everything rains down
            f = self.fall
            f["t"] += dt
            go = f["w"] < f["t"]
            f["v"][go, 1] += 1250 * dt
            f["x"][go] += f["v"][go] * dt
            z = f["x"][:, 1] > f["g"]
            hit = z & (f["v"][:, 1] > 60)
            f["x"][z, 1] = f["g"][z]
            f["v"][z] *= [.3, -.28]
            if hit.any() and self.rng.random() < .35:
                self.note(float(f["x"][np.nonzero(hit)[0][0], 0]), .35)
            if f["t"] > 2.6 and self.live:
                self.finish(f"*{self.n:,}* PIECES!")
            return
        if self.cutting is not None:
            self.cutting += dt / self.dur
            if self.cutting >= 1:
                self.cutting = None
                self.cut()
                self.note(0, .95, self.trk.mel.level(self.lv / self.levels))
                self.sound("zap" if self.tool in ("laser", "sword") else "snap", 0, .35)
                self.shake = max(self.shake, .12 + .02 * self.lv)
                self.next = self.t + max(.28, .85 - .05 * self.lv)
                if self.lv >= self.levels:
                    self.next = 1e9
                    self.end = self.t + 1.3
        elif self.t > self.next:
            self.cutting, self.dur = 0.0, max(.26, .75 - .045 * self.lv)
        if self.lv >= self.levels and self.t > self.end:
            c = (self.Q[:, :2] + self.Q[:, 2:]) / 2
            i = np.clip(np.round(c).astype(int), 0, 899)
            px = self.tex[i[:, 1], i[:, 0]]
            ok = px[:, 3] > 40
            x = (c[ok] - 450) * self.scale()
            n, r = len(x), self.rng
            h = np.zeros(80)
            g = np.empty(n)
            tx = x[:, 0] * .55 + r.normal(0, 135, n)
            order = np.argsort(-x[:, 1])
            area = 780 * .9 / 80
            for k in order:                                      # where each piece comes to rest: a heap
                j = int(np.clip((tx[k] + 390) / 780 * 80, 0, 79))
                j = min(range(max(0, j - 2), min(80, j + 3)), key=lambda u: h[u])
                g[k] = 384 - h[j]
                h[j] += (720 * 720 * .62 / n) / area * .72
            self.fall = dict(x=x, v=np.stack([(tx - x[:, 0]) * .9, r.uniform(-160, 20, n)], 1), w=(380 - x[:, 1]) / 780 * 1.1 + r.uniform(0, .15, n), g=g, t=0.0, c=px[ok, :3].copy())
            self.sound("shatter", 0, .7)

    def scale(self):
        return 720 / 900 * (1 + .006 * self.lv)

    def picture(self, n):
        """the thing with all its cuts, n x n pixels"""
        s = n / 900
        im = cv2.resize(self.tex, (n, n), interpolation=cv2.INTER_AREA)
        if self.lv:
            g = max(1, int(round((5.5 - .34 * self.lv) * n / 900)))
            p = np.round(self.Q * s).astype(int)
            a = im[..., 3].copy()
            for x0, y0, x1, y1 in p.tolist():
                a[y0:y0 + g, x0:x1] = 0
                a[y0:y1, x0:x0 + g] = 0
            im[..., 3] = a
        return im

    def draw(self, cv):
        if self.fall is not None:
            sz = math.sqrt(720 * 720 * .62 / max(1, self.n)) * .62
            cv.circles(self.fall["x"], np.full(len(self.fall["x"]), max(1.9, sz)), self.fall["c"], shine=False)
            return
        n = int(900 * self.scale() * cv.L.s)
        if self.pic is None or self.pic.shape[0] != n:
            self.pic = self.picture(n)
        cv.sprite(self.pic, (0, 0))
        if self.cutting is not None:
            k = self.cutting
            c = self.tc
            if self.lv % 2:
                a, b = (-410, -400 + 800 * k), (410, -400 + 800 * k)
            else:
                a, b = (-400 + 800 * k, -410), (-400 + 800 * k, 410)
            for w, f in ((20, .35), (10, 1)):
                cv.line(a, b, tuple(int(v * f) for v in c), w)
            cv.line(a, b, (255, 255, 255), 3)

    def counter(self):
        return f"Cuts\n{self.lv}\nPieces\n*{self.n:,}*"

    def thumb_ready(self):
        return self.lv >= 11 and self.cutting is not None and self.cutting > .5 and self.fall is None

    def thumb_words(self):
        return f"1 {word(self.o).upper()}", f"{self.n:,} PIECES"

    def info(self):
        self.headline = f"1 {word(self.o).title()} Cut Into {self.n:,} Pieces"
        return super().info()


# ====================================================================== 5. something nice is destroyed grain by grain
class Sculpture(Story):
    """st|sculpture|thing|attacker"""
    emoji = "😭"
    THINGS = ["snowman", "castle", "house", "icecream", "cake", "robot", "pyramid", "tree", "burger", "earth", "car", "doll", "rocket", "pumpkin",
              "cat", "penguin", "elephant", "dragon", "melon", "heart"]
    ATT = {"torch": ("BLOWTORCH", (255, 130, 30), "burn it down"), "waves": ("OCEAN", (40, 140, 255), "wash it away"), "tornado": ("TORNADO", (170, 180, 200), "take it all"),
           "hole": ("BLACK HOLE", (170, 90, 255), "swallow it"), "cannon": ("CANNON", (255, 190, 40), "knock it down"), "bugs": ("BUG ARMY", (120, 230, 70), "eat it all")}

    @classmethod
    def variants(cls):
        return [(a, b) for a in cls.THINGS for b in cls.ATT]

    def setup(self):
        r = self.rng
        self.o, self.a = self.p
        self.an, self.ac, self.verb = self.ATT[self.a]
        self.accent = self.ac
        self.trk.material({"torch": "bubble", "waves": "bubble", "hole": "glass"}.get(self.a, material(self.o)))
        self.trk.mel.inst = "kalimba" if self.a in ("torch", "waves") else self.trk.mel.inst
        self.cell = 8.0
        n = 88
        im = cast.paint(n * 2, self.o) if self.o in cast.CAST else things.obj(n * 2, self.o, color(self.o))
        im = cv2.resize(im, (n, n), interpolation=cv2.INTER_AREA)
        j, i = np.nonzero(im[..., 3] > 120)
        self.x = np.stack([(i - n / 2 + .5) * self.cell, (j - n / 2 + .5) * self.cell + 28], 1)
        self.x[:, 1] += 376 - self.x[:, 1].max()
        self.col = im[j, i, :3].copy()
        self.N = len(self.x)
        self.alive = np.ones(self.N, bool)
        self.home = self.x.copy()
        self.v = np.zeros((self.N, 2))
        self.life = np.zeros(self.N)                            # time left for loose grains
        self.T = float(r.uniform(19, 24))
        self.max_t = self.T + 6
        self.side = int(r.choice([-1, 1]))
        self.rest = r.random() < .3                              # sometimes a small rest survives
        self.hook = f"{self.an and '*' + self.an + '*'} vs {a_(self.o)}\nHow long can it *STAND*?"
        self.ap, self.k, self.shots, self.lev = np.array([self.side * 380.0, 100.0]), 0, [], 400.0
        self.next = 1.2
        self.bugs = np.stack([r.uniform(-380, 380, 5), np.full(5, 360.0)], 1)
        self.noise = r.uniform(0, 1, self.N)

    def left(self):
        return int(self.alive.sum())

    def take(self, idx, vel, life=1.0):
        self.alive[idx] = False
        self.v[idx] = vel
        self.life[idx] = life * self.rng.uniform(.7, 1.2, len(idx))
        f = self.left() / self.N
        if len(idx) and self.t - getattr(self, "nt", -1) > .1:
            self.nt = self.t
            self.note(float(self.x[idx[0], 0]), .5, self.trk.mel.level(1 - f))

    def quota(self, hold=0.0):
        """how many grains may go now"""
        u = max(0.0, (self.t - 1.0) / self.T)
        end = .96 if self.rest else 1.02
        return max(0, int(self.left() - self.N * (1 - end * min(1.0, u ** 1.25))))

    def nearest(self, score, n):
        i = np.nonzero(self.alive)[0]
        if n <= 0 or not len(i):
            return i[:0]
        n = min(n, len(i))
        s = score[i] + 16 * self.noise[i]
        return i[np.argpartition(s, n - 1)[:n]]

    def update(self, dt):
        r, t = self.rng, self.t
        loose = ~self.alive & (self.life > 0)
        self.life[loose] -= dt
        if self.a == "hole":
            d = self.ap - self.x[loose]
            q = np.hypot(*d.T)[:, None] + 5
            self.v[loose] += (d / q * 2600 + np.stack([-d[:, 1], d[:, 0]], 1) / q * 900) * dt
            self.v[loose] *= 1 - 3 * dt
            z = np.nonzero(loose)[0][q[:, 0] < 78]
            self.life[z] = 0
        elif self.a == "tornado":
            d = self.x[loose, 0] - self.ap[0]
            self.v[loose, 0] += (-d * 40 + 2300 * np.sin(t * 11 + self.noise[loose] * 6.28)) * dt
            self.v[loose, 1] += -700 * dt
        else:
            self.v[loose, 1] += (900 if self.a != "torch" else 620) * dt
        self.x[loose] += self.v[loose] * dt
        if self.a in ("cannon", "bugs", "torch"):
            z = loose & (self.x[:, 1] > 378)
            self.x[z, 1] = 378
            self.v[z] *= [.6, -.25]
        if not self.live:
            return
        i = np.nonzero(self.alive)[0]
        if self.a == "torch":
            if len(i):
                tgt = self.x[i[np.argmax(self.side * self.x[i, 0] - .35 * self.x[i, 1])]]
                self.ap += (tgt + [self.side * 105, 10] - self.ap) * min(1, 4 * dt)
                self.take(self.nearest(np.hypot(*(self.x - self.ap).T), self.quota()), np.array([0., 20.]) + r.normal(0, 40, 2), 1.5)
            if r.random() < 7 * dt:
                self.sound("sizzle", self.ap[0], .3)
        elif self.a == "waves":
            ph = (t % 2.6) / 2.6
            h = 120 + 640 * min(1, t / self.T)
            self.lev = 395 - h * math.sin(math.pi * ph) ** 2 * .9
            if ph > .42 and ph < .62:
                wet = self.x[:, 1] > self.lev - 10
                n = min(self.quota(), int(self.N * .03) + 1)
                z = self.nearest(np.where(wet, -self.side * self.x[:, 0] * .4 - self.x[:, 1] * .25, 9e3), n)
                z = z[wet[z]] if t < self.T else z
                self.take(z, np.array([self.side * -260., -60.]), .9)
            if t > self.next:
                self.next = t + 2.6
                self.sound("splash", 0, .7)
                self.shake = max(self.shake, .25)
        elif self.a == "tornado":
            self.ap[0] = 330 * math.cos(t * .85) * self.side
            z = self.nearest(np.abs(self.x[:, 0] - self.ap[0]) + .3 * (self.x[:, 1] + 380), min(self.quota(), 60))
            z = z[np.abs(self.x[z, 0] - self.ap[0]) < 90] if t < self.T else z
            self.take(z, np.array([0., -260.]), 1.6)
            if r.random() < 2.2 * dt:
                self.sound("whoosh", self.ap[0], .35)
        elif self.a == "hole":
            self.ap = np.array([260 * math.cos(t * .5) * self.side, -290 + 50 * math.sin(t)])
            self.take(self.nearest(np.hypot(*(self.x - self.ap).T), self.quota()), np.zeros(2), 3.0)
        elif self.a == "cannon":
            if t > self.next and len(i):
                self.next = t + max(.42, 1.5 - t / self.T * 1.1)
                tgt = self.x[r.choice(i)]
                a = np.array([self.side * 400.0, 340.0])
                T = .42
                self.shots.append(dict(x=a, v=(tgt - a) / T + [0, -.5 * 1100 * T], tgt=tgt, t=T))
                self.sound("boom", a[0], .45)
            for s in self.shots:
                s["x"] = s["x"] + s["v"] * dt
                s["v"] = s["v"] + [0, 1100 * dt]
                s["t"] -= dt
                if s["t"] <= 0:
                    q = self.quota()
                    z = self.nearest(np.hypot(*(self.x - s["tgt"]).T), max(q, 12))
                    d = self.x[z] - s["tgt"]
                    self.take(z, unit(s["v"]) * 260 + d * 5 + r.normal(0, 120, (len(z), 2)) - [0, 160], 1.6)
                    self.boom(s["tgt"], self.col[z[0]] if len(z) else self.ac, n=24, kind="crush", gain=.7, shake=.5)
            self.shots = [s for s in self.shots if s["t"] > 0]
            # what has no support falls
            if int(t * 60) % 12 == 0 and len(i):
                cols = np.round(self.home[:, 0] / self.cell).astype(int)
                low = np.full(cols.max() - cols.min() + 1, -9e9)
                np.maximum.at(low, cols[i] - cols.min(), self.x[i, 1])
                ground = np.full_like(low, 376.0)
                drop = np.clip(ground - low, 0, 9)
                air = np.array([drop[max(0, k - 3):k + 4].min() for k in range(len(drop))])
                self.x[i, 1] += np.minimum(air, 9)[cols[i] - cols.min()]
        else:                                                    # bugs walk to the edge and eat
            for k in range(len(self.bugs)):
                if len(i):
                    d = np.hypot(*(self.x[i] - self.bugs[k]).T)
                    g = self.x[i[int(d.argmin())]] - self.bugs[k]
                    self.bugs[k] += unit(g) * min(150 + 10 * t, np.linalg.norm(g) * 8) * dt
            z = self.nearest(np.min([np.hypot(*(self.x - b).T) for b in self.bugs], 0), self.quota())
            self.take(z, r.normal(0, 60, 2) - [0, 60], .25)
            if len(z) and r.random() < 8 * dt:
                self.sound("chomp", self.x[z[0], 0], .4)
        f = self.left() / self.N
        if self.t > self.T + 1 and f <= .05:
            self.alive[:] &= self.rest
            self.finish(f"*{100 * self.left() / self.N:.0f}%* LEFT - IT STANDS!" if self.rest and self.left() else "*0%* LEFT!")

    def timeout(self):
        self.finish(f"*{100 * self.left() / self.N:.0f}%* LEFT!")

    def draw(self, cv):
        a, t = self.a, self.t
        if a == "hole":
            cv.circle(self.ap, 62, self.ac)
            for k in range(3):
                q = t * 4 + k * 2.1
                u = np.linspace(0, 1, 14)
                rr = 60 + 70 * u
                cv.poly(self.ap + np.stack([rr * np.cos(q - 2 * u), rr * np.sin(q - 2 * u)], 1), self.ac, 6, closed=False)
            cv.circle(self.ap, 52, (0, 0, 0))
        cv.rect(-420, 380, 420, 392, (70, 74, 92))
        show = self.alive | (self.life > 0)
        rr = np.where(self.alive, self.cell * .62, self.cell * .5)
        cv.circles(self.x[show], rr[show], self.col[show], shine=False)
        r = np.random.default_rng(int(t * 60))
        if a == "torch":
            b = self.ap + [self.side * 8, 0]
            n = 90
            f = r.uniform(0, 1, n)
            p = b + np.stack([-self.side * (f * 130) + r.normal(0, 4, n), r.normal(0, 1, n) * (4 + 26 * f) - 16 * f], 1)
            c = np.array([(255, 255, 220), (255, 220, 70), (255, 140, 30), (230, 60, 20)], np.uint8)[np.minimum(3, (f * 4).astype(int))]
            cv.circles(p, 15 * (1 - .55 * f), c, shine=False)
            s = self.side
            cv.poly([b + [0, -13], b + [s * 60, -20], b + [s * 60, 20], b + [0, 13]], (150, 156, 172), fill=True)
            cv.poly([b + [s * 52, -10], b + [s * 120, 20], b + [s * 104, 70], b + [s * 48, 22]], (40, 90, 200), fill=True)
        elif a == "waves":
            x = np.linspace(-420, 420, 60)
            for k, (c, o) in enumerate((((16, 70, 150), 16), ((40, 140, 235), 0))):
                y = self.lev + o * -1 + 12 * np.sin(x * .02 + t * 5 + k) + 6 * np.sin(x * .05 - t * 7)
                y = np.minimum(y, 392)
                p = np.vstack([np.stack([x, y], 1), [(420, 396), (-420, 396)]])
                if k == 0:
                    cv.poly(np.stack([x, y - 4], 1), (225, 245, 255), 7, closed=False)
                q = cv.img.copy()
                cv.poly(p, c, fill=True)
                cv2.addWeighted(cv.img, .55, q, .45, 0, dst=cv.img)
        elif a == "tornado":
            for k, y in enumerate(np.linspace(-380, 372, 20)):
                w = 34 + (372 - y) * .15
                f = .45 + .3 * math.sin(t * 15 + k)
                cv.ellipse((self.ap[0] + 14 * math.sin(t * 8 + k * .6), y), w, 10, .06, tuple(int(v * f) for v in self.ac), 6)
        elif a == "cannon":
            s = self.side
            p = np.array([s * 400.0, 345.0])
            cv.line(p, p + [-s * 52, -44], (60, 64, 80), 40)
            cv.circle(p + [0, 16], 24, (130, 84, 48))
            cv.circle(p + [0, 16], 24, (70, 44, 24), 5)
            for q in self.shots:
                cv.circle(q["x"], 19, (44, 46, 58))
                cv.circle(q["x"] - [6, 6], 6, (190, 196, 210))
        elif a == "bugs":
            for k, b in enumerate(self.bugs):
                for j in range(3):
                    w = 6 * math.sin(t * 22 + j * 2 + k)
                    cv.line(b + [(j - 1) * 12 - 4, 0], b + [(j - 1) * 14 + w, 24], (24, 40, 16), 5)
                cv.circle(b, 21, (24, 60, 16))
                cv.circle(b, 17, self.ac)
                for s in (-7, 7):
                    cv.circle(b + [s, -7], 6, (255, 255, 255))
                    cv.circle(b + [s, -6], 3, (0, 0, 0))

    def counter(self):
        return f"{word(self.o).capitalize()} left\n*{100 * self.left() / self.N:.0f}%*"

    def thumb_ready(self):
        return self.left() < .55 * self.N

    def thumb_words(self):
        return "100%", f"{100 * self.left() / self.N:.0f}% LEFT"

    def info(self):
        self.headline = f"{self.an.title()} vs {a_(self.o).title()}"
        return super().info()


# ====================================================================== 6. thousands of balls that start as one
class Rainbow(Story):
    """st|rainbow|bowl|power|colours"""
    emoji = "🌈"
    glow_gain = 0.42
    BOWL = ["parabola", "circle", "ellipse", "vee", "valley", "waves", "square", "egg"]
    LOOK = {"rainbow": (0, 1), "fire": (-.04, .17), "ice": (.45, .72), "neon": (.72, 1.08)}

    @classmethod
    def variants(cls):
        return [(b, n, c) for b in cls.BOWL for n in ("8192", "16384", "32768") for c in cls.LOOK]

    def setup(self):
        r = self.rng
        self.b, self.N, self.look = self.p[0], int(self.p[1]), self.p[2]
        self.trk.material("glass")
        h0, h1 = self.LOOK[self.look]
        self.col = hsv_arr(np.linspace(h0, h1, self.N), .92, 1.0)
        x0 = {"parabola": 120, "circle": 70, "ellipse": 90, "vee": 130, "valley": 150, "waves": 40, "square": 110, "egg": 80}[self.b] * r.uniform(.7, 1.5) * r.choice([-1, 1])
        eps = .01 if self.b == "parabola" else 10 ** r.uniform(-2.2, -1.2)
        self.x = np.stack([x0 + np.linspace(0, eps, self.N), np.full(self.N, {"square": -250., "vee": -115., "waves": -175.}.get(self.b, -300.))], 1)
        self.x0, self.eps = x0, eps
        self.v = np.zeros((self.N, 2))
        if self.b in ("square", "egg", "circle"):
            self.v[:, 0] = r.uniform(60, 190)
        if self.b == "parabola":                                # one point, a small fan of directions: opens like a curtain
            w = r.uniform(45, 80)
            self.v[:, 0] = np.linspace(-w, w, self.N)
        self.g = float(r.uniform(700, 900))
        self.sub = []
        self.E = (.5 * (self.v ** 2).sum(1) - self.g * self.x[:, 1])
        self.hook = str(r.choice([f"This is not 1 ball\nIt is *{self.N:,}* balls", f"*{self.N:,}* balls dropped\nfrom *ONE* point", f"1 ball hides *{self.N:,}*\nWatch what happens"]))
        self.T = float(r.uniform(23, 27))
        self.max_t = self.T
        self.mixed = False
        self.bn, self.last, self.trail = 0, -1.0, None
        if self.b != "parabola":
            self.tune(float(r.uniform(4.0, 5.5)))
            self.sub = []
        self.bn, self.last = 0, -1.0
        self.trail = None

    def tune(self, when):
        """find the start width with which the balls are clearly apart at time `when`"""
        keep, n = (self.x, self.v, self.E), 120
        lo, hi = -7.0, 0.7
        for _ in range(7):
            e = (lo + hi) / 2
            self.x = np.stack([self.x0 + np.linspace(0, 10 ** e, n), np.full(n, keep[0][0, 1])], 1)
            self.v, self.E = keep[1][:n].copy(), None
            self.E = .5 * (self.v ** 2).sum(1) - self.g * self.x[:, 1]
            for _ in range(int(when * 120)):
                self.move(1 / 120)
            if np.hypot(*self.x.std(0)) > 45:
                hi = e
            else:
                lo = e
        self.x = np.stack([self.x0 + np.linspace(0, 10 ** lo, self.N), keep[0][:, 1]], 1)
        self.v, self.E = keep[1], .5 * (keep[1] ** 2).sum(1) - self.g * self.x[:, 1]

    def wall(self, x):
        """f > 0 outside, gradient"""
        X, Y = x[:, 0], x[:, 1]
        b = self.b
        if b == "circle":
            return X * X + Y * Y - 392 ** 2, np.stack([2 * X, 2 * Y], 1)
        if b == "ellipse":
            return (X / 400) ** 2 + (Y / 330) ** 2 - 1, np.stack([2 * X / 400 ** 2, 2 * Y / 330 ** 2], 1)
        if b == "egg":
            k = 1 + .0011 * Y
            return (X / (300 * k)) ** 2 + (Y / 390) ** 2 - 1, np.stack([2 * X / (300 * k) ** 2, 2 * Y / 390 ** 2 - 2 * X * X / (300 ** 2 * k ** 3) * .0011], 1)
        if b == "square":
            return (np.abs(X) / 385) ** 6 + (np.abs(Y) / 385) ** 6 - 1, np.stack([6 * np.sign(X) * (np.abs(X) / 385) ** 5 / 385, 6 * np.sign(Y) * (np.abs(Y) / 385) ** 5 / 385], 1)
        if b == "parabola":
            return Y - (385 - .0046 * X * X), np.stack([.0092 * X, np.ones_like(X)], 1)
        if b == "vee":
            q = np.sqrt(X * X + 900)
            return Y - (415 - 1.35 * q), np.stack([1.35 * X / q, np.ones_like(X)], 1)
        if b == "valley":
            q = (X / 400)
            return Y - (385 - 620 * q ** 4), np.stack([4 * 620 * q ** 3 / 400, np.ones_like(X)], 1)
        return (Y - (345 - 560 * (X / 400) ** 2 + 36 * np.cos(X * .045)),
                np.stack([1120 * X / 160000 + 36 * .045 * np.sin(X * .045), np.ones_like(X)], 1))

    def move(self, dt):
        h = dt / 3
        total, m = 0, []
        for _ in range(3):
            self.v[:, 1] += self.g * h
            self.x = self.x + self.v * h
            self.sub = self.sub[-71:] + [self.x]
            f, n = self.wall(self.x)
            m = np.nonzero(f > 0)[0]
            if len(m):
                g = n[m]
                q = (g * g).sum(1)
                self.x[m] -= (f[m] / q)[:, None] * g
                n1 = g / np.sqrt(q)[:, None]
                vn = (self.v[m] * n1).sum(1)
                o = vn > 0
                self.v[m[o]] -= 2 * vn[o, None] * n1[o]
                s2 = np.maximum(2 * (self.E[m] + self.g * self.x[m, 1]), 100.0)          # no energy is ever lost
                self.v[m] *= np.sqrt(s2 / ((self.v[m] ** 2).sum(1) + 1e-9))[:, None]
                total += int(o.sum())
        return total, m

    def update(self, dt):
        total, m = self.move(dt)
        if self.live and not self.mixed and self.b != "parabola" and np.abs(np.diff(self.x[::2, 0])).mean() > 15:
            self.mixed = True                                     # the silk is torn: stop while it is still beautiful
            self.max_t = min(self.max_t, max(self.t + 3.0, 16.0))
        if total and self.live:
            self.bn += total
            f = total / self.N
            if f > .25 or self.t - self.last > .075:
                self.last = self.t
                self.note(float(self.x[m[0], 0]) if len(m) else 0, min(.95, .28 + 2.2 * f ** .5), None if f > .25 else self.trk.mel.level(self.t / self.T))

    def timeout(self):
        self.finish(f"*{self.N:,}* BALLS!")

    def outline(self):
        X = np.linspace(-412, 412, 160)
        if self.b in ("circle", "ellipse", "square", "egg"):
            a = np.linspace(0, 2 * math.pi, 200)
            u = np.stack([np.cos(a), np.sin(a)], 1)
            lo, hi = np.zeros(200), np.full(200, 620.0)
            for _ in range(28):
                m = (lo + hi) / 2
                out = self.wall(u * m[:, None])[0] > 0
                hi, lo = np.where(out, m, hi), np.where(out, lo, m)
            return u * (lo[:, None] + 4), True
        y = X * 0 - self.wall(np.stack([X, X * 0], 1))[0]
        k = y > -395
        return np.stack([X[k], y[k] + 4], 1), False

    def draw(self, cv):
        L = cv.L
        new = getattr(cv, "trail_of", None) is not self
        if new:
            cv.trail_of, cv.trail, cv.trail_t = self, np.zeros_like(cv.img), self.t - 1 / 60
            self.line = self.outline()
        tr = cv.trail
        n = 72 if new else int(round((self.t - cv.trail_t) * 360))      # all positions since the last picture: no gaps in the silk
        cv.trail_t = self.t
        for k, x in enumerate(self.sub[-n:] if n else []):
            if k % 6 == 0:
                cv2.convertScaleAbs(tr, dst=tr, alpha=.93, beta=0)
            self.stamp(tr, x, L)
        px, py = L.cx + self.x[:, 0] * L.s, L.cy + self.x[:, 1] * L.s
        if np.ptp(px) < 22 and np.ptp(py) < 22 if len(px) else False:              # still together: show one shiny ball
            p = ((px.mean() - L.cx) / L.s, (py.mean() - L.cy) / L.s)
            cv.circle(p, 13, (255, 70, 110))
            cv.circle((p[0] - 4, p[1] - 4), 4, (255, 220, 230))
        np.maximum(cv.img, tr, out=cv.img)
        cv.poly(self.line[0], tuple(int(v * .3) for v in self.accent), 15, closed=self.line[1])
        cv.poly(self.line[0], self.accent, 6, closed=self.line[1])

    def stamp(self, tr, x, L):
        w = max(1, int(round(1.7 * L.s)))
        px = np.round(L.cx + x[:, 0] * L.s).astype(int)
        py = np.round(L.cy + x[:, 1] * L.s).astype(int)
        ok = (px > 1) & (py > 1) & (px < L.W - w - 1) & (py < L.H - w - 1)
        px, py, c = px[ok], py[ok], self.col[ok]
        for i in range(w):
            for j in range(w):
                tr[py + i, px + j] = c

    def counter(self):
        return f"Balls\n*{self.N:,}*\nBounces\n{self.bn:,}"

    def thumb_start(self):
        return 0.5
    thumb_start = 0.5

    def thumb_ready(self):
        s = self.x[:, 0].std()
        return self.t > 4 and math.hypot(s, self.x[:, 1].std()) > 85 and np.abs(np.diff(self.x[::2, 0])).mean() < 15 and (self.b != "parabola" or self.t > 8)

    def thumb_words(self):
        return "1 BALL", f"{self.N:,} BALLS"

    def info(self):
        self.headline = f"1 Ball Becomes {self.N:,}"
        return super().info()


# ====================================================================== 7. how many floors can it break?
class Floors(Story):
    """st|floors|floor|a-b-c-d-e"""
    emoji = "🔨"
    FLOOR = {"glass": ("GLASS", (150, 225, 255), "glassbreak"), "wood": ("WOODEN", (205, 145, 80), "snap"), "ice": ("ICE", (190, 240, 255), "glassbreak"), "brick": ("BRICK", (215, 95, 70), "crush")}
    SETS = [("popcorn", "egg", "football", "anvil", "moon"), ("balloon", "cookie", "melon", "car", "earth"), ("chick", "apple", "pumpkin", "elephant", "sun"),
            ("snowflake", "donut", "tennis", "robot", "rocket"), ("flower", "orange", "gem", "house", "anvil"), ("bubble", "cheese", "coin", "snowman", "pyramid"),
            ("bee", "mouse", "cat", "dragon", "elephant"), ("mushroom", "burger", "cake", "car", "castle"), ("popcorn", "candy", "dice", "anvil", "earth"),
            ("smiley", "strawberry", "football", "melon", "galaxy"), ("ghost", "button", "crab", "penguin", "moon"), ("star", "duck", "pizza", "tnt", "sun"),
            ("heart", "frog", "pumpkin", "gift", "house"), ("eye", "virus", "robot", "elephant", "planet")]

    @classmethod
    def variants(cls):
        return [(f, "-".join(s)) for f in cls.FLOOR for s in cls.SETS]

    def setup(self):
        r = self.rng
        self.f, s = self.p
        self.items = s.split("-")
        self.fn, self.fc, self.fs = self.FLOOR[self.f]
        self.n = 9
        self.trk.material("glass" if self.f in ("glass", "ice") else "wood")
        self.power = [0, int(r.integers(1, 3)), int(r.integers(2, 5)), int(r.integers(5, 8)), 99]
        self.hook = f"How many *{self.fn}* floors\ncan each one *BREAK*?"
        self.max_t = 45
        self.res = []
        self.k = -1
        self.ycam = 0.0
        self.new()

    def new(self):
        self.k += 1
        self.o = self.items[self.k]
        self.R = [34, 42, 50, 70, 105][self.k]
        self.x, self.v, self.rot = np.array([self.rng.uniform(-90, 90), -350.0 - self.R]), np.array([0.0, 0.0]), 0.0
        self.alive = np.ones(self.n, bool)
        self.crack = np.zeros(self.n)
        self.pw, self.broke, self.wait, self.t0 = self.power[self.k], 0, None, self.t
        self.slow = 0.0

    def fy(self, k):
        return -215 + k * 66

    def update(self, dt):
        if not self.live:
            return
        if self.slow > 0:                                        # a short freeze at every break
            self.slow -= dt
            dt = dt * .12
        self.v[1] += 1500 * dt
        self.x = self.x + self.v * dt
        self.rot += self.v[0] * .01 * dt
        low = self.x[1] + self.R * .9
        for k in np.nonzero(self.alive)[0]:
            y = self.fy(k)
            if low > y and self.v[1] > 0:
                if self.pw > 0:
                    self.pw -= 1
                    self.broke += 1
                    self.alive[k] = False
                    self.v[1] *= .72
                    self.slow = .05
                    self.note(self.x[0], .9, self.trk.mel.level(self.broke / self.n))
                    self.sound(self.fs, self.x[0], .6)
                    q = np.stack([self.rng.uniform(-300, 300, 46), np.full(46, y)], 1)
                    self.fx.burst(q, self.fc, speed=330, r=8, life=.8, rng=self.rng)
                    self.shake = max(self.shake, .2 + .12 * self.k)
                else:
                    self.x[1] = y - self.R * .9
                    if self.v[1] > 90:
                        self.note(self.x[0], .6)
                        self.crack[k] = min(1.0, .25 + .25 * self.k)
                        self.v[0] += self.rng.uniform(-60, 60)
                    self.v[1] *= -.32
                    if self.wait is None:
                        self.wait = self.t + 1.6
                break
        if self.x[1] > 385 - self.R * .9:
            self.x[1] = 385 - self.R * .9
            if self.v[1] > 90:
                self.boom(self.x + [0, self.R * .8], color(self.o), n=40, gain=.8, shake=.9)
            self.v[1] *= -.25
            if self.wait is None:
                self.wait = self.t + 1.3
        if self.wait and self.t > self.wait:
            self.res.append((self.o, self.broke))
            if self.k == len(self.items) - 1:
                self.finish(f"{word(self.o).upper()}: *{self.broke}* FLOORS!")
            else:
                self.new()

    def draw(self, cv):
        cv.rect(-330, -240, 330, 388, (10, 12, 20))
        for s in (-1, 1):
            cv.rect(min(s * 322, s * 346), -240, max(s * 322, s * 346), 392, (74, 80, 100))
        a = min(1.0, (self.t - self.t0) / .3)
        for k in range(self.n):
            if self.alive[k]:
                y = self.fy(k) + (1 - a) * 500
                cv.rect(-322, y, 322, y + 15, tuple(int(c * .62) for c in self.fc))
                cv.rect(-322, y, 322, y + 5, self.fc)
                if self.crack[k]:
                    r = np.random.default_rng(k)
                    for _ in range(int(9 * self.crack[k])):
                        x = self.x[0] + r.normal(0, 60)
                        cv.line((x, y), (x + r.normal(0, 16), y + 15), (10, 12, 20), 3)
                cv.label(str(k + 1), (-366, y + 6), 24, (150, 156, 176))
        cv.rect(-420, 388, 420, 400, (110, 116, 140))
        self.put(cv, self.o, self.x, self.R, self.rot)

    def counter(self):
        return f"{word(self.o).capitalize()}\n*{self.broke}*\n{'floor' if self.broke == 1 else 'floors'} broken"

    def thumb_ready(self):
        return self.k == len(self.items) - 1 and self.broke >= 4

    def thumb_words(self):
        return f"{word(self.items[0]).upper()}: 0", f"{word(self.items[-1]).upper()}: ALL!"

    def info(self):
        self.headline = f"How Many {self.fn.title()} Floors Can {a_(self.items[-2]).title()} Break?"
        return super().info()


# ====================================================================== 8. it eats everything, up to the universe
class Eater(Story):
    """st|eater|hero|journey"""
    emoji = "🕳️"
    HERO = ["hole", "monster", "cat", "fish", "dragon", "frog", "mouse", "virus", "robot"]
    WAY = {"kitchen": ("popcorn", "cookie", "donut", "pizza", "cake", "melon", "house"), "space": ("bubble", "rocket", "moon", "earth", "planet", "sun", "galaxy"),
           "farm": ("flower", "bee", "chick", "duck", "cat", "house", "castle"), "city": ("coin", "tennis", "robot", "car", "tree", "house", "pyramid"),
           "sea": ("bubble", "fish", "crab", "penguin", "shark", "castle", "earth"), "all": ("virus", "egg", "cat", "car", "castle", "earth", "galaxy"),
           "toys": ("button", "dice", "football", "robot", "rocket", "castle", "moon"), "sweet": ("candy", "strawberry", "icecream", "donut", "cake", "burger", "snowman")}

    @classmethod
    def variants(cls):
        return [(h, w) for h in cls.HERO for w in cls.WAY if h not in cls.WAY[w]]

    def setup(self):
        r = self.rng
        self.h, self.wn = self.p
        self.way = self.WAY[self.wn]
        self.trk.material("bubble")
        self.hc = {"hole": (170, 90, 255), "monster": (255, 205, 40)}.get(self.h) or color(self.h)
        self.name = {"hole": "black hole", "monster": "monster"}.get(self.h) or word(self.h)
        self.hook = f"The {self.name} eats *EVERYTHING*\nCan it eat the *{word(self.way[-1]).upper()}*?"
        self.x, self.v, self.R = np.zeros(2), np.zeros(2), 30.0
        self.lv, self.eaten, self.zoom, self.ang, self.bite = 0, 0, 1.0, 0.0, 0.0
        self.max_t = 42
        self.old = []
        self.food()

    def food(self):
        r = self.rng
        self.n = [13, 12, 11, 10, 9, 7, 1][self.lv]
        self.fr = [25, 28, 32, 37, 44, 54, 160][self.lv]
        a = np.arange(self.n) * 2.4 + r.uniform(0, 6)
        d = np.sqrt(np.linspace(.2, 1, self.n)) * 315
        self.fx_ = np.stack([d * np.cos(a), d * np.sin(a)], 1) if self.n > 1 else np.array([[0.0, -190.0]])
        self.fl = np.ones(self.n, bool)
        self.R0 = self.R = 46.0 if self.lv < 6 else 74.0
        self.born = self.t

    def update(self, dt):
        self.ang += 3 * dt
        self.bite = max(0.0, self.bite - 5 * dt)
        if not self.live:
            return
        i = np.nonzero(self.fl)[0]
        if not len(i):
            if self.lv == 6:
                self.finish(f"IT ATE THE *{word(self.way[-1]).upper()}!*")
                return
            self.lv += 1
            self.sound("whoosh", 0, .6)
            self.food()
            return
        d = self.fx_[i] - self.x
        q = np.hypot(*d.T)
        j = int(q.argmin())
        sp = 470 + 40 * self.lv if self.lv < 6 else 120
        self.v += (d[j] / (q[j] + 1e-6) * sp - self.v) * min(1, 9 * dt)
        if self.lv == 6:                                         # the last one is huge: it fights back, then shrinks into the hero
            if q[0] < self.R + self.fr * .7:
                self.v *= 1 - 8 * dt
                self.fr -= 50 * dt
                self.R += 38 * dt
                self.fx_[0] += (self.x - self.fx_[0]) * min(1, 1.4 * dt)
                self.shake = max(self.shake, .35)
                if self.rng.random() < 12 * dt:
                    self.note(self.x[0], .7, self.trk.mel.level(max(0, 1 - self.fr / 160)))
                    self.sound("chomp", self.x[0], .5)
                    self.bite = 1.0
                if self.fr < 14:
                    self.fl[0] = False
                    self.eaten += 1
                    self.boom(self.x, color(self.way[-1]), n=110, speed=800, shake=1.0)
        else:
            near = i[q < self.R + self.fr * .55]
            for k in near:
                self.fl[k] = False
                self.eaten += 1
                self.bite = 1.0
                self.R += 70 / self.n
                self.note(self.fx_[k, 0], .85, self.trk.mel.level(1 - (self.fl.sum()) / self.n))
                self.sound("chomp", self.fx_[k, 0], .45)
                self.fx.burst(self.fx_[k], color(self.way[self.lv]), n=9, speed=280, r=4, life=.4, rng=self.rng)
        self.x = self.x + self.v * dt

    def timeout(self):
        self.finish(f"*{self.eaten}* EATEN!")

    def draw(self, cv):
        k = min(1.0, (self.t - self.born) / .35)
        z = 1 + 1.4 * (1 - k) ** 2 if self.lv else 1.0            # zoom out at every new size
        rr = np.random.default_rng(4)
        cv.circle((0, 0), 408, (9, 10, 24))
        self.ring(cv, 402, self.hc)
        for p, w in zip(rr.uniform(-400, 400, (70, 2)), rr.uniform(1, 3, 70)):
            p = p * z
            if p @ p < 395 ** 2:
                cv.circle(p, w, (70, 74, 110))
        if self.lv == 6:
            self.hero(cv, z)
        for j in np.nonzero(self.fl)[0]:
            o = self.way[self.lv]
            w = 0.0 if self.lv < 6 else np.random.default_rng(int(self.t * 60)).normal(0, .02)
            self.put(cv, o, self.fx_[j] * z, self.fr * 1.25 * (1 + .06 * math.sin(self.t * 5 + j)) * k + 3, .15 * math.sin(self.t * 3 + j) + w)
        if self.lv < 6:
            self.hero(cv, z)

    def hero(self, cv, z):
        R, c = self.R * (1 + .18 * self.bite), self.x * z
        if self.h == "hole":
            for q in range(4):
                u = np.linspace(0, 1, 14)
                a = self.ang + q * math.pi / 2 - 2.2 * u
                d = R * (1 + .9 * u)
                cv.poly(c + np.stack([d * np.cos(a), d * np.sin(a)], 1), self.hc, max(2, R * .12), closed=False)
            cv.circle(c, R * 1.1, self.hc)
            cv.circle(c, R * .96, (0, 0, 0))
        elif self.h == "monster":
            a0 = math.atan2(self.v[1], self.v[0])
            g = .15 + .55 * (.5 + .5 * math.sin(self.t * 15))
            a = np.linspace(a0 + g, a0 + 2 * math.pi - g, 40)
            cv.poly(np.vstack([c + R * np.stack([np.cos(a), np.sin(a)], 1), [c]]), self.hc, fill=True)
            e = c + R * .5 * np.array([math.cos(a0 - 1.3), math.sin(a0 - 1.3)])
            cv.circle(e, R * .2, (255, 255, 255))
            cv.circle(e, R * .1, (0, 0, 0))
        else:
            self.put(cv, self.h, c, R * 1.2, .12 * math.sin(self.t * 12), self.v[0] < 0)

    def counter(self):
        return f"Now eating\n*{word(self.way[self.lv], 2 if self.lv < 6 else 1).capitalize()}*\nEaten: {self.eaten}"

    def thumb_ready(self):
        return self.lv == 6 and self.fr < 140

    def thumb_words(self):
        return f"EATS {word(self.way[0], 2).upper()}", f"EATS {word(self.way[-1]).upper()}"

    def info(self):
        self.headline = f"A {self.name.title()} That Eats The {word(self.way[-1]).title()}"
        return super().info()


# ====================================================================== 9. how many weigh as much as ...
class Scale(Story):
    """st|scale|heavy|small"""
    emoji = "⚖️"
    HEAVY = ["anvil", "elephant", "car", "robot", "house", "rocket", "moon", "castle", "dragon", "snowman"]
    SMALL = ["donut", "egg", "coin", "chick", "gem", "cookie", "football", "melon", "apple", "duck", "smiley", "cat", "strawberry", "frog", "pumpkin", "ball"]

    @classmethod
    def variants(cls):
        return [(a, b) for a in cls.HEAVY for b in cls.SMALL]

    def setup(self):
        r = self.rng
        self.h, self.o = self.p
        self.trk.material(material(self.o))
        self.pts = np.array([(-190, -250), (190, -250), (160, 150), (-160, 150)], float)
        self.V = Vessel(self.pts, e=.35)
        self.P = Pile(self.V, (0, 900), e=.35)
        self.rad = float(r.uniform(13, 17))
        self.N = int(self.V.area * .70 / (math.pi * self.rad ** 2))
        self.T = float(r.uniform(16, 20))
        self.max_t = self.T + 14
        self.hook = f"How many {word(self.o, 2)}\nweigh as much as *1 {word(self.h).upper()}*?"
        self.tilt, self.tv, self.n, self.fly = -1.0, 0.0, 0, None         # -1 = heavy side down
        self.pal = [tuple(int(v) for v in c) for c in PALETTES[int(r.integers(len(PALETTES)))]]
        self.one = cast.CAST.get(self.o, things.OBJECTS.get(self.o))[2]

    def side(self, s):
        """position of the pan on side s (-1 heavy, +1 pile)"""
        return np.array([s * 205.0, 120.0 * s * self.tilt])

    def update(self, dt):
        P, r = self.P, self.rng
        u = min(1.0, self.t / self.T)
        want = int(1 + (self.N - 1) * u ** 2.1)
        if self.live and self.n < min(want, self.N) and self.t > .4:
            for _ in range(min(3, want - self.n)):
                P.add([r.uniform(-90, 90), -232], [r.uniform(-40, 40), 260], self.rad, (255, 255, 255), int(r.integers(6)))
                self.n += 1
        hits = P.step(dt)
        if self.live and P.pairs.size and r.random() < .5:
            k = P.pairs[-1]
            if k.max() < len(P) and np.linalg.norm(P.v[k[0]]) + np.linalg.norm(P.v[k[1]]) > 150:
                self.note(150 + P.x[k[0], 0], .55 if self.n < 60 else .4, self.trk.mel.level(self.n / self.N))
        for b, m, imp in hits:
            if len(m) and imp.max() > 180 and self.n < 25:
                self.note(150, .7)
        bal = self.n / self.N
        goal = -1.0 if bal < .8 else -1 + (bal - .8) / .2 * .85
        if self.n >= self.N:
            goal = 1.0
        self.tv += ((goal - self.tilt) * (26 if self.n < self.N else 60) - self.tv * 6) * dt
        self.tilt += self.tv * dt
        if self.n >= self.N and self.tilt > .55 and self.fly is None:
            self.fly = [np.array([-205.0, -120 * self.tilt - 10]), np.array([-60.0, -900.0]), 0.0]
            self.boom(self.side(1) + [0, 160], (255, 255, 255), n=40, gain=.9, shake=1.0)
            self.finish(f"1 {word(self.h).upper()} = *{self.N:,}* {word(self.o, 2).upper()}")
        if self.fly:
            self.fly[1][1] += 900 * dt
            self.fly[0] += self.fly[1] * dt
            self.fly[2] += 5 * dt

    def timeout(self):
        self.finish(f"*{self.n:,}* {word(self.o, 2).upper()}!")

    def draw(self, cv):
        a, b = self.side(-1), self.side(1)
        cv.poly([(-70, 392), (70, 392), (16, -60), (-16, -60)], (70, 76, 100), fill=True)
        cv.line((-205, -50 + a[1] * .55), (205, -50 + b[1] * .55), self.accent, 18)
        cv.circle((0, -50), 22, (235, 238, 245))
        q = a + [0, 70]
        cv.poly([q + [-150, 0], q + [150, 0], q + [120, 26], q + [-120, 26]], (200, 205, 220), fill=True)
        cv.line((-205, -50 + a[1] * .55), q, (150, 156, 176), 5)
        if self.fly is None:
            self.put(cv, self.h, q - [0, 132], 140, .02 * math.sin(self.t * 3))
        elif self.fly[0][1] < 700:
            self.put(cv, self.h, self.fly[0] - [0, 70], 140, self.fly[2])
        off = b + [0, 60]
        P = self.P
        cv.poly(self.pts + off, (14, 16, 26), fill=True)
        for k in range(len(P)):
            c = None if self.one else self.pal[int(P.tag[k]) % len(self.pal)]
            self.put(cv, self.o, P.x[k] + off, P.r[k] * 1.12, P.x[k, 0] * .06, col=c)
        p = self.pts + off
        cv.poly(np.array([p[0], p[3], p[2], p[1]]), (225, 230, 242), 9, closed=False)

    def counter(self):
        return f"{word(self.o, 2).capitalize()}\n*{self.n:,}*"

    def thumb_ready(self):
        return self.n > .9 * self.N and self.tilt > -.75

    def thumb_words(self):
        return f"1 {word(self.h).upper()}", f"= {self.N:,}?"

    def info(self):
        self.headline = f"1 {word(self.h).title()} Weighs {self.N:,} {word(self.o, 2).title()}"
        return super().info()


# ====================================================================== 10. get out before you freeze
class Freeze(Story):
    """st|freeze|hero|fate|shape"""
    emoji = "🥶"
    FATE = {"ice": ("*FREEZE* solid", (150, 225, 255), "glassbreak"), "stone": ("turn to *STONE*", (150, 150, 160), "thud"), "gold": ("turn to *GOLD*", (255, 200, 40), "ding"),
            "bomb": ("*EXPLODE*", (255, 90, 40), "boom")}
    HERO = ["ball", "cat", "frog", "chick", "penguin", "mouse", "smiley", "ghost", "duck", "crab", "egg", "virus", "bee", "fish"]

    @classmethod
    def variants(cls):
        return [(h, f, s) for h in cls.HERO for f in cls.FATE for s in ("ring", "double")]

    def setup(self):
        r = self.rng
        self.h, self.f, self.s = self.p
        self.ft, self.fc, self.snd = self.FATE[self.f]
        self.accent = self.fc if self.f != "stone" else (255, 214, 40)
        self.trk.material(material(self.h))
        self.fuse = float(r.uniform(2.3, 2.9))
        self.hook = f"{self.fuse:.0f} seconds to *ESCAPE*\nor they {self.ft}"
        self.rings = [390.0] if self.s == "ring" else [390.0, 250.0]
        self.ang = list(r.uniform(0, 6.28, 2))
        self.om = [float(r.choice([-1, 1]) * r.uniform(.7, 1.1)), float(r.choice([-1, 1]) * r.uniform(.9, 1.4))]
        self.gap = .125 if self.s == "ring" else .15
        self.R = 34.0 if self.s == "ring" else 28.0
        self.col = color(self.h, (90, 255, 60))
        self.dead = np.zeros((0, 2))
        self.n = 0
        self.max_t = 36
        self.out = False
        self.spawn()

    def spawn(self):
        a = self.rng.uniform(0, 6.28)
        self.n += 1
        self.x, self.v, self.left, self.last = np.zeros(2), 520 * np.array([math.cos(a), math.sin(a)]), self.fuse, self.fuse
        if len(self.dead):                                       # start at a free place near the middle
            for _ in range(60):
                p = self.rng.uniform(-150, 150, 2)
                if np.hypot(*(self.dead - p).T).min() > 2.1 * self.R:
                    self.x = p
                    break

    def update(self, dt):
        self.ang = [a + o * dt for a, o in zip(self.ang, self.om)]
        self.x = self.x + self.v * dt
        if self.out:
            if self.live and np.linalg.norm(self.x) > 450:
                self.finish(f"NUMBER *{self.n}* GETS OUT!")
            return
        self.v[1] += 260 * dt
        q = np.linalg.norm(self.x)
        if self.n >= 7:                                          # the later ones have learned where the gap is
            k = 0 if len(self.rings) == 1 or q > self.rings[1] + self.R else 1
            self.v = self.v + (1.04 * self.rings[k] * np.array([math.cos(self.ang[k]), math.sin(self.ang[k])]) - self.x) * (self.n - 5) * 1.3 * dt
        u = self.x / (q + 1e-9)
        for k, R in enumerate(self.rings):
            if abs(q - R) < self.R:
                da = abs((math.atan2(u[1], u[0]) - self.ang[k] + math.pi) % (2 * math.pi) - math.pi)
                if da < self.gap * (390 / R) ** .8 - self.R / R * .5:
                    if k == 0 and q > R + self.R * .2:
                        self.out = True
                        self.v = u * 620
                        self.sound("whoosh", self.x[0], .6)
                        self.boom(self.x, self.col, n=50, kind=None, shake=.5)
                    continue
                s = -1 if q < R else 1
                vn = self.v @ u * s
                if vn < 0:
                    self.v = self.v - 2 * vn * s * u
                    a = self.rng.normal(0, .22)
                    c, z = math.cos(a), math.sin(a)
                    self.v = np.array([c * self.v[0] - z * self.v[1], z * self.v[0] + c * self.v[1]])
                    self.note(self.x[0], .85)
                self.x = u * (R + s * self.R)
        if len(self.dead):
            d = self.x - self.dead
            q = np.hypot(*d.T)
            k = int(q.argmin())
            if q[k] < 2 * self.R:
                w = d[k] / (q[k] + 1e-9)
                vn = self.v @ w
                if vn < 0:
                    self.v = self.v - 1.95 * vn * w
                    self.note(self.x[0], .6)
                    self.trk.tok(self.t, .5)
                self.x = self.dead[k] + w * 2 * self.R
        self.v *= 1 + np.clip((540 - np.linalg.norm(self.v)) / 540, -.5, .5) * 3 * dt
        self.left -= dt
        if int(self.left * 2) != int(self.last * 2) and self.left < 1.6:
            self.sound("tick", 0, .5)
        self.last = self.left
        if self.left <= 0:
            self.sound(self.snd, self.x[0], .7)
            self.fx.burst(self.x, self.fc, n=26, speed=360, r=5, life=.6, rng=self.rng, spread=self.R * .5)
            self.shake = max(self.shake, .3)
            if self.f == "bomb":
                self.gap += .012
            else:
                self.dead = np.vstack([self.dead, self.x])
            self.gap += .022 + (.07 if self.n >= 7 else 0)
            self.spawn()

    def timeout(self):
        self.finish(f"*{self.n}* TRIED...")

    def draw(self, cv):
        cv.circle((0, 0), 396, (8, 9, 18))
        for k, R in enumerate(self.rings):
            g = self.gap * (390 / R) ** .8
            for w, f in ((17, .32), (8, 1)):
                cv.arc((0, 0), R + 5, self.ang[k] + g, self.ang[k] + 2 * math.pi - g, tuple(int(v * f) for v in hsv(self.hue + .3 * k, .75, 1)), w)
        for p in self.dead:
            self.put(cv, self.h, p, self.R * 1.0, col=tuple(int(.25 * a + .75 * b) for a, b in zip(self.col, self.fc)))
            cv.circle(p, self.R * 1.02, self.fc, 5)
        if np.linalg.norm(self.x) < 700:
            k = 1 - max(0, self.left) / self.fuse
            self.put(cv, self.h, self.x, self.R * 1.1, .2 * math.sin(self.t * 8), self.v[0] < 0, self.col if self.h in ("ball", "egg", "virus") else None)
            if not self.out:
                cv.arc(self.x, self.R * 1.3, -math.pi / 2, -math.pi / 2 + 2 * math.pi * max(.01, 1 - k), (255, int(255 * (1 - k)), 60), 6)

    def counter(self):
        return f"Number\n*{self.n}*\n{max(0, self.left):.1f} s left"

    def thumb_ready(self):
        return self.n >= 6

    def thumb_words(self):
        return "TRY 1", f"TRY {self.n}"

    def info(self):
        self.headline = f"Number {self.n} Gets Out: {word(self.h, 2).title()} vs Time"
        return super().info()


# ====================================================================== 11. the race
class Race(Story):
    """st|race|cast|track"""
    emoji = "🏁"
    TEAM = {"animals": ("cat", "frog", "penguin", "mouse", "duck", "bee"), "food": ("donut", "pizza", "burger", "melon", "cookie", "apple"),
            "space": ("earth", "moon", "sun", "planet", "star", "rocket"), "sport": ("football", "tennis", "dice", "coin", "ball", "button"),
            "scary": ("ghost", "pumpkin", "virus", "eye", "dragon", "crab"), "party": ("cake", "gift", "balloon", "candy", "icecream", "heart"),
            "sea": ("fish", "shark", "crab", "penguin", "bubble", "duck"), "winter": ("snowman", "snowflake", "penguin", "gift", "tree", "house"),
            "garden": ("flower", "bee", "mushroom", "strawberry", "frog", "chick"), "mixed": ("robot", "smiley", "egg", "anvil", "gem", "cheese")}
    TRACK = ["pegs", "spinners", "stairs", "mixed"]

    @classmethod
    def variants(cls):
        return [(a, b) for a in cls.TEAM for b in cls.TRACK]

    def setup(self):
        r = self.rng
        self.team, self.track = self.TEAM[self.p[0]], self.p[1]
        self.trk.material("wood")
        self.hook = f"Which one *WINS* the race?\nPick *ONE* now!"
        self.n, self.R, self.Wx = 6, 31.0, 375.0
        self.L = float(r.uniform(4300, 5000)) * (.74 if self.track == "stairs" else 1)
        self.x = np.stack([np.linspace(-280, 280, 6)[r.permutation(6)], r.uniform(-330, -300, 6)], 1)
        self.v = r.normal(0, 30, (6, 2))
        self.cam = -60.0
        self.pegs, self.bars, self.spin = [], [], []
        y, k = 120.0, 0
        while y < self.L - 350:
            kind = self.track if self.track != "mixed" else ["pegs", "spinners", "stairs"][k % 3]
            if kind == "pegs":
                for j in range(5):
                    for i in range(6 + j % 2):
                        self.pegs.append((-345 + (i + .5 * (j % 2 == 0)) * 125 - (30 if j % 2 else 0), y + j * 88, 13))
                y += 560
            elif kind == "spinners":
                for s in (-1, 1):
                    self.spin.append([s * 190.0, y + 60, 150.0, r.uniform(0, 3), float(s * r.uniform(1.6, 2.8))])
                self.spin.append([0.0, y + 300, 130.0, r.uniform(0, 3), float(r.uniform(-2.4, 2.4))])
                y += 520
            else:
                for j in range(4):
                    s = 1 if j % 2 else -1
                    self.bars.append(((s * 390, y + j * 250), (s * -150 + r.uniform(-25, 25), y + j * 250 + 210)))
                y += 1120
            k += 1
        self.pegs = np.array(self.pegs, float) if self.pegs else np.zeros((0, 3))
        self.gate = 1.6
        self.max_t = 50
        self.rank = list(range(6))
        self.win = None
        self.stuck = np.zeros(6)

    def update(self, dt):
        r = self.rng
        for s in self.spin:
            s[3] += s[4] * dt
        if self.t > self.gate:
            self.v[:, 1] += 620 * dt
        self.v[:, 1] = np.minimum(self.v[:, 1], 560)
        self.x = self.x + self.v * dt
        imp, at = 0.0, 0
        for i in range(6):
            p, v = self.x[i], self.v[i]
            con = []
            if abs(p[0]) > self.Wx - self.R:
                con.append((np.array([-math.copysign(1, p[0]), 0.0]), abs(p[0]) - self.Wx + self.R, None))
            if len(self.pegs):
                z = np.nonzero(np.abs(self.pegs[:, 1] - p[1]) < 60)[0]
                for k in z:
                    d = p - self.pegs[k, :2]
                    q = math.hypot(*d)
                    if q < self.R + self.pegs[k, 2]:
                        con.append((d / (q + 1e-9), self.R + self.pegs[k, 2] - q, None))
            seg = [(np.array(a), np.array(b), None) for a, b in self.bars if a[1] - 60 < p[1] < b[1] + 60]
            for s in self.spin:
                if abs(s[1] - p[1]) < s[2] + 40:
                    u = np.array([math.cos(s[3]), math.sin(s[3])]) * s[2]
                    seg.append((np.array(s[:2]) - u, np.array(s[:2]) + u, s))
            for a, b, s in seg:
                ab = b - a
                t = min(1, max(0, (p - a) @ ab / (ab @ ab)))
                d = p - a - t * ab
                q = math.hypot(*d)
                if q < self.R + 9:
                    wv = None
                    if s is not None:
                        e = a + t * ab - np.array(s[:2])
                        wv = np.array([-e[1], e[0]]) * s[4]
                    con.append((d / (q + 1e-9), self.R + 9 - q, wv))
            for j in range(i + 1, 6):
                d = p - self.x[j]
                q = math.hypot(*d)
                if q < 2 * self.R:
                    n = d / (q + 1e-9)
                    o = (2 * self.R - q) / 2
                    self.x[i] += n * o
                    self.x[j] -= n * o
                    vr = (self.v[i] - self.v[j]) @ n
                    if vr < 0:
                        self.v[i] -= .85 * vr * n
                        self.v[j] += .85 * vr * n
                        if -vr > imp:
                            imp, at = -vr, i
            for n, dep, wv in con:
                self.x[i] += n * dep
                vn = (self.v[i] - (wv if wv is not None else 0)) @ n
                if vn < 0:
                    self.v[i] -= 1.5 * vn * n
                    if -vn > imp and -vn > 70:
                        imp, at = -vn, i
            self.stuck[i] = self.stuck[i] + dt if abs(self.v[i, 1]) < 40 and self.t > self.gate else 0
            if self.stuck[i] > .8:
                self.v[i] += [r.normal(0, 260), -120]
                self.stuck[i] = 0
        if imp > 70 and self.live:
            self.note(self.x[at, 0], min(.9, .3 + imp / 600))
        lead = self.x[:, 1].max()
        # the last ones get a little push: it stays exciting
        self.v[:, 1] += np.clip((lead - self.x[:, 1]) * .55 - 60, 0, 260) * dt * (self.t > self.gate)
        self.cam += (min(lead - 110, self.L - 250) - self.cam) * min(1, 3.2 * dt)
        if self.live:
            self.rank = list(np.argsort(-self.x[:, 1]))
        if self.live and lead > self.L:
            self.win = self.rank[0]
            self.boom(np.array([self.x[self.win, 0], self.L - self.cam]), (255, 220, 60), n=90, speed=700, kind=None, shake=.6)
            self.finish(f"THE {word(self.team[self.win]).upper()} *WINS!*")
        late = self.x[:, 1] > self.L + 70
        self.x[late, 1] = self.L + 70
        self.v[late] *= .5

    def timeout(self):
        self.win = self.rank[0]
        self.finish(f"THE {word(self.team[self.win]).upper()} *WINS!*")

    def draw(self, cv):
        H = 440 if cv.L.H <= cv.L.W else 600
        c = self.cam
        cv.rect(-self.Wx, -H, self.Wx, H, (10, 11, 20))
        for k in range(int((c - H) // 160), int((c + H) // 160) + 1):
            cv.rect(-self.Wx, k * 160 - c, self.Wx, k * 160 - c + 80, (14, 16, 29))
        y = self.L - c
        if y < H + 60:
            for i in range(20):
                for j in range(2):
                    cv.rect(-self.Wx + i * 37.5, y + j * 24, -self.Wx + (i + 1) * 37.5, y + j * 24 + 24, (245, 245, 250) if (i + j) % 2 else (24, 24, 30))
        for x, py, q in self.pegs[np.abs(self.pegs[:, 1] - c) < H + 30] if len(self.pegs) else []:
            cv.circle((x, py - c), q, hsv(py / 900 + self.hue, .7, 1))
            cv.circle((x - 4, py - c - 4), 4, (255, 255, 255))
        for a, b in self.bars:
            if abs(a[1] - c) < H + 150:
                cv.line((a[0], a[1] - c), (b[0], b[1] - c), hsv(a[1] / 900 + self.hue, .7, 1), 18)
        for s in self.spin:
            if abs(s[1] - c) < H + 160:
                u = np.array([math.cos(s[3]), math.sin(s[3])]) * s[2]
                p = np.array([s[0], s[1] - c])
                cv.line(p - u, p + u, hsv(s[1] / 900 + self.hue, .7, 1), 18)
                cv.circle(p, 13, (240, 242, 250))
        if self.t < self.gate:
            cv.rect(-self.Wx, -262 - c - 8, self.Wx, -262 - c, (255, 70, 80))
        for i in self.rank[::-1]:
            p = self.x[i] - [0, c]
            if abs(p[1]) < H:
                self.put(cv, self.team[i], p, self.R * 1.25, self.x[i, 0] * .012, self.v[i, 0] < -60)
        f = self.x[self.rank[0]] - [0, c + 52]
        cv.poly([f + [-15, -14], f + [-7, -6], f + [0, -18], f + [7, -6], f + [15, -14], f + [12, 5], f + [-12, 5]], (255, 214, 40), fill=True)
        for s in (-1, 1):
            cv.rect(min(s * self.Wx, s * (self.Wx + 9)), -H, max(s * self.Wx, s * (self.Wx + 9)), H, self.accent)

    def counter(self):
        return "\n".join(f"{k + 1}. {'*' if k == 0 else ''}{word(self.team[i]).capitalize()}{'*' if k == 0 else ''}" for k, i in enumerate(self.rank[:4 if self.live else 3]))

    def thumb_ready(self):
        return float(self.x[:, 1].max()) > .5 * self.L

    thumb_start = 1.0

    def thumb_words(self):
        return "WHO", "WINS?"

    def info(self):
        self.headline = "Which One Wins The Race? " + f"{word(self.team[0]).title()} vs {word(self.team[1]).title()}"
        return super().info()


# ====================================================================== 12. the blender
class Blender(Fill):
    """st|blender|thing|glass"""
    emoji = "🌪️"
    star = True
    T = (18, 23)
    unit = "PIECES"
    THINGS = ["candy", "melon", "orange", "strawberry", "apple", "donut", "cookie", "pizza", "burger", "cake", "icecream", "gem", "egg", "pumpkin", "cheese", "flower", "doll", "ice", "car", "football"]
    JAR = {"jug": [(-250, -330), (250, -330), (185, 215), (-185, 215)], "cup": [(-215, -330), (215, -330), (215, 215), (-215, 215)],
           "round": [(-170, -330), (170, -330), (270, -60), (235, 130), (150, 215), (-150, 215), (-235, 130), (-270, -60)]}

    @classmethod
    def variants(cls):
        return [(a, b) for a in cls.THINGS for b in cls.JAR]

    def __init__(self, key, seed):
        self.p, self.shake = key.split("|")[2:], 0.0
        super().__init__(seed)
        self.key = key

    def setup(self):
        r = self.rng
        self.o, self.j = self.p
        self.trk.material("glass" if self.o in ("candy", "gem", "ice") else "soft")
        self.V = Vessel(np.array(self.JAR[self.j], float), e=.45)
        im = cast.paint(64, self.o) if self.o in cast.CAST else things.obj(64, self.o, color(self.o))
        px = im[im[..., 3] > 200][:, :3]
        self.pal = px[r.integers(0, len(px), 256)]
        self.byage = False
        self.frame_col = (225, 235, 245)
        self.accent = hsv(self.hue, .7, 1)
        self.rb = float(r.uniform(5.4, 6.6))
        self.target = int(self.V.area * .9 / (math.pi * self.rb ** 2))
        self.T = float(r.uniform(*self.T))
        self.max_t = self.T + 10
        self.r0 = 62.0
        self.P = Pile(self.V, (0, 760), e=.4)
        self.n_hit, self.fullness, self._chk, self.last_hit = 0, 0.0, 0.0, 0.0
        self.machine_area = .03
        self.k = 3
        self.blade = Disc((0, 176), 66, omega=16, kick=520)
        self.P.bodies = [self.blade]
        self.P.add([r.uniform(-60, 60), -260], [0, 0], self.r0, self.pal[0], 0, .9)
        self.hook = f"*1* {word(self.o)} in a blender\nHow many *PIECES*?"

    def radius(self):
        u = min(1.0, math.log(max(1, len(self.P))) / math.log(self.target) * 1.12)
        return self.r0 * (self.rb / self.r0) ** u

    def machine(self, hits, dt):
        P = self.P
        got = False
        for b, m, imp in hits:
            if b is self.blade:
                got = self.split(m, 3, kick=230, cool=.22, up=330) > 0 or got
        if self.behind():
            q = P.x - self.blade.c
            z = np.nonzero((np.hypot(*q.T) < 66 + 2.6 * P.r + 30) & (P.cool <= 0))[0]
            self.split(z, 3, kick=230, cool=.22, up=330)
            P.v[:, 1] += 500 * dt
        P.v[:, 0] += 420 * np.sin(self.t * 3 + P.x[:, 1] * .01) * dt * (1 - self.fullness)
        if got and self.rng.random() < .3:
            self.sound("crush", 0, .22)
        self.shake = max(self.shake, .06)

    def frame(self, dt):
        self.shake = max(0.0, self.shake - dt)
        super().frame(dt)

    def draw(self, cv):
        p = self.V.pts
        cv.poly([(-150, 246), (150, 246), (205, 392), (-205, 392)], (46, 50, 66), fill=True)
        cv.poly([(-150, 246), (150, 246), (205, 392), (-205, 392)], (84, 90, 112), 5)
        cv.rect(-190, 218, 190, 248, (84, 90, 112))
        cv.circle((0, 322), 30, self.accent if self.live else (90, 94, 110))
        cv.circle((0, 322), 30, (235, 238, 246), 5)
        for k in (-1, 1):
            cv.circle((k * 84, 326), 13, (110, 116, 138))
        hx = p[:, 0].max()
        cv.poly([(hx - 22, -250), (hx + 90, -220), (hx + 72, 60), (hx - 46, 90)], (200, 210, 224), 22, closed=False)
        cv.poly(p, (12, 14, 24), fill=True)
        P = self.P
        if len(P) < 90:
            for k in range(len(P)):
                self.put(cv, P.x[k], P.r[k], k)
        else:
            cv.circles(P.x, P.r, P.col)
        a = self.blade.angle
        for s in range(4):
            q = a + s * math.pi / 2
            w = 66 * math.cos(q)
            cv.poly([(0, 190), (w, 168 + 14 * math.sin(q)), (w * .9, 184 + 14 * math.sin(q))], (225, 230, 240), fill=True)
        cv.circle((0, 190), 15, (120, 126, 146))
        cv.poly(p, (90, 100, 120), 15)
        cv.poly(p, self.frame_col, 6)
        cv.line((p[:, 0].min() + 34, -280), (p[:, 0].min() + 58, 60), (120, 134, 156), 7)
        cv.rect(p[:, 0].min() - 12, -360, p[:, 0].max() + 12, -330, (64, 70, 90))

    def put(self, cv, x, r, k):
        cv.sprite(actor(self.o, 2.2 * r * cv.L.s, self.t * 2 + k * 2.4), x)

    def thumb_words(self):
        return f"1 {word(self.o).upper()}", f"{len(self.P):,} PIECES"

    def info(self):
        self.headline = f"1 {word(self.o).title()} Blended Into {len(self.P):,} Pieces"
        return super().info()


# ====================================================================== 13. never put it in the microwave
class Microwave(Story):
    """st|microwave|a-b-c-d"""
    emoji = "🔥"
    FOOD = ["egg", "popcorn", "melon", "balloon", "burger", "icecream", "cheese", "donut", "strawberry", "pumpkin", "snowman", "cake", "coin", "bubble", "orange", "gem",
            "football", "pizza", "duck", "chick", "fish", "candy", "robot", "sun", "ice", "virus", "apple", "cookie"]

    @classmethod
    def variants(cls):
        f, n = cls.FOOD, len(cls.FOOD)
        return [("-".join((f[i], f[(i + a) % n], f[(i + b) % n], f[(i + c) % n])),) for i in range(n) for a, b, c in ((1, 2, 3), (5, 11, 16), (3, 9, 20), (7, 13, 22))]

    def setup(self):
        self.items = self.p[0].split("-")
        self.trk.material("bubble")
        self.hook = f"Never put *THESE* in the microwave\nWhich one *EXPLODES* most?"
        self.k, self.splat, self.door, self.max_t = -1, [], None, 45
        self.done = 0
        self.new()

    def new(self):
        self.k += 1
        self.o = self.items[self.k]
        self.t0, self.T = self.t, float([3.2, 3.6, 4.0, 5.0][self.k] * self.rng.uniform(.9, 1.1))
        self.gone, self.beat, self.puff = None, 0, 0.0

    def update(self, dt):
        if not self.live:
            return
        u = (self.t - self.t0) / self.T
        r = self.rng
        if self.gone is None:
            b = int((self.t - self.t0) * (2 + 5 * u))
            if b != self.beat:
                self.beat = b
                self.note(0, .4 + .4 * u, self.trk.mel.level(u))
            if u >= 1:
                last = self.k == len(self.items) - 1
                self.gone = self.t
                self.done += 1
                c = color(self.o, (255, 90, 120))
                n = 60 + 50 * self.k
                self.boom(np.array([-60.0, 20.0]), c, n=n, speed=620 + 190 * self.k, r=9, gain=.8, shake=.5 + .25 * self.k)
                self.fx.burst(np.array([-60.0, 20.0]), (255, 220, 90), n=40, speed=520, r=8, life=.5, rng=r, spread=20)
                self.sound("splash", 0, .5)
                for _ in range(16 + 14 * self.k):
                    self.splat.append((r.uniform(-315, 185), r.uniform(-185, 200), r.uniform(7, 24) * (1 + .15 * self.k), tuple(int(v * r.uniform(.6, 1)) for v in c)))
                if last:
                    self.door = [np.array([-65.0, 8.0]), np.array([-260.0, -520.0]), 0.0]
                    self.sound("glassbreak", 0, .9)
        elif self.t - self.gone > (1.1 if self.k < len(self.items) - 1 else 1.5):
            if self.k < len(self.items) - 1:
                self.sound("beep", 0, .5)
                self.new()
            else:
                self.finish("THE MICROWAVE *DIED!*")

    def frame(self, dt):
        if self.door:
            self.door[1][1] += 900 * dt
            self.door[0] += self.door[1] * dt
            self.door[2] += 4 * dt
        super().frame(dt)

    def draw(self, cv):
        u = min(1.0, (self.t - self.t0) / self.T)
        on = self.gone is None
        cv.rect(-400, -270, 400, 290, (58, 62, 78))
        cv.rect(-390, -260, 390, 280, (92, 98, 118))
        for s in (-330, 330):
            cv.rect(s - 34, 290, s + 34, 312, (36, 38, 48))
        g = (.35 + .15 * math.sin(self.t * 18)) if on else .12
        cv.rect(-335, -205, 205, 225, (int(255 * g), int(190 * g), int(70 * g)))
        for x, y, q, c in self.splat:
            cv.circle((x, y), q, c)
            cv.circle((x + q * .9, y + q * .6), q * .45, c)
        cv.ellipse((-60, 178), 190, 22, 0, (200, 214, 230), 5)
        if on:
            w = .03 + .25 * u ** 3
            sz = 92 * (1 + .55 * u ** 2 + .05 * math.sin(self.t * (12 + 40 * u)))
            p = np.array([-60.0 + 9 * u ** 2 * math.sin(self.t * 70), 168 - sz * .93])
            if u > .45:
                cv.circle(p, sz * 1.12, tuple(int(v * (u - .4) * 1.2) for v in (255, 70, 20)))
            self.put(cv, self.o, p, sz, w * math.sin(self.t * 14))
            for k in range(3):
                x = np.linspace(-325, 195, 30)
                cv.poly(np.stack([x, -120 + k * 110 + 12 * np.sin(x * .05 + self.t * 14 + k * 2)], 1), (255, int(170 - 90 * u), 60), 3, closed=False)
        if self.door is None:                                    # the door with its window
            cv.rect(-345, -215, 215, 235, (30, 32, 42), 18)
            cv.line((-310, -180), (-210, -180), (220, 228, 240), 5)
        else:
            c, a = self.door[0], self.door[2]
            q = np.array([(-280, -225), (280, -225), (280, 225), (-280, 225)], float) @ np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]]) + c
            cv.poly(q, (30, 32, 42), 18)
        cv.rect(240, -235, 380, 265, (34, 36, 48))
        cv.rect(252, -218, 368, -150, (8, 14, 12))
        cv.label(f"0:{max(0, math.ceil(self.T - (self.t - self.t0))):02d}" if on else "!!!", (310, -184), 40, (90, 255, 130) if u < .7 and on else (255, 70, 60))
        for i in range(3):
            for j in range(4):
                cv.circle((276 + i * 34, -104 + j * 44), 13, (112, 118, 140))
        cv.rect(262, 110, 358, 150, (60, 170, 90))
        cv.rect(262, 170, 358, 210, (200, 60, 60))

    def counter(self):
        return f"Now inside\n*{word(self.o).capitalize()}*\n{self.k + 1} of {len(self.items)}"

    def thumb_ready(self):
        return self.k == len(self.items) - 1 and self.gone is not None and self.t - self.gone > .10

    def thumb_words(self):
        return f"{word(self.items[0]).upper()}", "BOOM!"

    def info(self):
        self.headline = f"Never Put {a_(self.items[-1]).title()} In The Microwave"
        return super().info()


STORIES = {"chase": Chase, "mission": Mission, "dig": Dig, "slice": Slice, "sculpture": Sculpture, "rainbow": Rainbow, "floors": Floors,
           "eater": Eater, "scale": Scale, "freeze": Freeze, "race": Race, "blender": Blender, "microwave": Microwave}


GOOD = {"freeze": (16, 34), "dig": (15, 35), "chase": (13.5, 36), "race": (14, 44)}          # seconds: these end by chance


def make(key, seed):
    """a story; the ones that end by chance are rehearsed (without pictures) until one has a good length"""
    c = STORIES[key.split("|")[1]]
    lo, hi = GOOD.get(key.split("|")[1], (0, 0))
    best = (1e9, seed)
    for i in range(10 if hi else 0):
        q = seed + i * 7919
        s = c(key, q)
        while s.live and s.t < hi + 1:
            s.frame(1 / 30)
        best = min(best, (max(lo - s.t, s.t - hi, 0), q))
        if not best[0]:
            break
    return c(key, best[1])


def all_keys(name):
    return ["|".join(("st", name) + tuple(v)) for v in STORIES[name].variants()]


def plan(rng, n, mem, taken=()):
    """n stories: every template at most once per video, variants never twice, actors that rested longest first."""
    used = {k.split("|")[1] for k in taken if k.startswith("st|")}
    actors = {a for k in taken if k.startswith("st|") for q in k.split("|")[2:] for a in q.split("-")}
    names = [t for t in STORIES if t not in used]
    names.sort(key=lambda t: (-mem.rest("t:" + t), rng.random()))
    out = []
    for t in names:
        if len(out) >= n:
            break
        keys = all_keys(t)
        free = [k for k in keys if not mem.used(k)]
        if not free:                                           # every version was shown: the oldest ones may come back
            free = sorted(keys, key=lambda k: mem.d["rules"].get(k, 0))[:max(3, len(keys) // 4)]
        best = None
        for k in rng.sample(free, min(60, len(free))):
            q = [a for p in k.split("|")[2:] for a in p.split("-")]
            s = sum(min(8, mem.rest("s:" + a)) for a in q) / len(q) - 6 * sum(a in actors for a in q) + rng.random() * 2
            if best is None or s > best[0]:
                best = (s, k, q)
        out.append(best[1])
        actors |= set(best[2])
    return out


# ------------------------------------------------------------------ more versions, so a cast does not come back for 100+ videos
Chase.PAIRS += [("shark", "duck"), ("cat", "chick"), ("dragon", "snowman"), ("robot", "mouse"), ("bee", "strawberry"), ("crab", "fish"),
                ("monster", "smiley"), ("rocket", "moon"), ("elephant", "cheese"), ("virus", "apple"), ("frog", "flower"), ("ghost", "penguin")]
Race.TEAM.update({"fruit": ("apple", "orange", "melon", "strawberry", "pumpkin", "cheese"), "pets": ("cat", "mouse", "fish", "chick", "duck", "frog"),
                  "toys": ("dice", "button", "football", "doll", "robot", "car"), "sky": ("sun", "moon", "star", "balloon", "rocket", "bee"),
                  "faces": ("smiley", "ghost", "eye", "virus", "snowman", "penguin"), "sweets": ("donut", "cookie", "candy", "cake", "icecream", "popcorn"),
                  "home": ("house", "tree", "gift", "heart", "coin", "egg"), "wild": ("elephant", "shark", "crab", "dragon", "frog", "bee"),
                  "planets": ("earth", "moon", "planet", "sun", "star", "galaxy"), "heavy": ("anvil", "elephant", "car", "house", "robot", "castle"),
                  "tiny": ("bee", "chick", "button", "coin", "egg", "mouse"), "round": ("ball", "tennis", "football", "orange", "planet", "bubble"),
                  "night": ("moon", "ghost", "star", "eye", "pumpkin", "virus"), "beach": ("crab", "fish", "duck", "shark", "melon", "sun"),
                  "farm": ("chick", "egg", "duck", "cat", "apple", "pumpkin")})
Floors.FLOOR.update({"steel": ("STEEL", (175, 185, 200), "crush"), "jelly": ("JELLY", (255, 95, 175), "splash"), "stone": ("STONE", (150, 140, 128), "crush")})
Floors.SETS += [("chick", "donut", "melon", "robot", "galaxy"), ("bee", "egg", "tennis", "elephant", "castle")]
Eater.HERO += ["shark", "crab", "duck", "penguin", "ghost"]
Dig.SET += [("frog", "ice", "strawberry"), ("chick", "crate", "cookie"), ("smiley", "brick", "gem"), ("fish", "ice", "crab"), ("bee", "gift", "flower"),
            ("ghost", "brick", "moon"), ("crab", "crate", "fish"), ("duck", "gift", "cake")]
Blender.THINGS += ["dice", "coin", "mushroom", "snowman", "tree", "house", "rocket", "earth", "moon", "robot", "crab", "duck"]
Rainbow.LOOK["gold"] = (.09, .17)
Chase.PAIRS += [("cat", "duck"), ("shark", "crab"), ("dragon", "chick")]
Blender.THINGS += ["popcorn", "virus"]
Race.TEAM["party2"] = ("balloon", "gift", "cake", "star", "heart", "smiley")
Eater.HERO += ["elephant"]
Dig.SET += [("penguin", "crate", "fish"), ("mouse", "ice", "cheese")]
