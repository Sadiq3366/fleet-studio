"""Invents simulations: machine + rule + (enemy machine) + objects + container + world. A memory file makes sure that no
combination (= no kind of simulation) ever comes back, in any video of any channel.

An invented simulation is written as a key:  mix|machine|effect|enemy|object|object2|world|shape
"""
import json
import math
import os

import cv2
import numpy as np

import stories
import things
from draw import hsv
from fillers import NICE, PALETTES, Fill
from machines import EATERS, MACHINES
from pile import Pile, Vessel
from things import OBJECTS, WORLDS

EFFECTS = {"x2": 0.17, "x3": 0.16, "x4": 0.08, "convert": 0.19, "grow": 0.12, "evolve": 0.14, "race": 0.14}
SHAPES = ["box", "circle", "hexagon", "octagon", "triangle", "diamond", "jar", "bulb", "bottle", "heart", "star", "pot"]
FLOOR = ["box", "jar", "pot", "octagon", "hexagon", "circle"]
FRAMES = ["neon", "wood", "gold", "stripes", "rope", "steel", "double", "dots"]
NICE = {**NICE, "pot": "pot"}
SILHOUETTES = ["cat", "ghost", "mushroom", "egg", "pumpkin", "frog", "doll", "apple", "strawberry", "snowman", "house", "robot", "penguin", "heart", "star", "burger", "icecream", "cake", "duck"]
NUM = {2: "TWO", 3: "THREE", 4: "FOUR"}
CHAINS = [["egg", "chick", "cat"], ["bubble", "planet", "star"], ["coin", "gem", "heart"], ["candy", "donut", "pizza"],
          ["snowflake", "ball", "pumpkin"], ["virus", "frog", "ghost"], ["flower", "bee", "cookie"], ["button", "dice", "smiley"],
          ["mushroom", "orange", "melon"], ["tennis", "football", "balloon"], ["eye", "virus", "smiley"], ["popcorn", "cookie", "donut"]]


def silhouette(name):
    """outline of an object as a container"""
    im = things.obj(600, name, (255, 90, 90))
    m = (im[..., 3] > 128).astype(np.uint8)
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (75, 75)))
    c = max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)[:, 0].astype(float)
    k = np.ones(13) / 13                                          # smooth outline
    c = np.stack([np.convolve(np.r_[c[-6:, i], c[:, i], c[:6, i]], k, "valid") for i in (0, 1)], 1)[::4]
    lo, hi = c.min(0), c.max(0)
    return (c - (lo + hi) / 2) * min(800 / (hi[1] - lo[1]), 840 / (hi[0] - lo[0]))


def key_of(m):
    return "|".join(["mix", m["a"], m["e"], m["b"], m["o"], m["o2"], m["w"], m["c"]])


def rule_of(m):
    return f"{m['a']}+{m['e']}+{m['b']}"


def parse(key):
    return dict(zip(("a", "e", "b", "o", "o2", "w", "c"), key.split("|")[1:]))


def compatible(a, b):
    if not b:
        return True
    A, B = MACHINES[a], MACHINES[b]
    if a == b or A.zone == B.zone or {A.gravity, B.gravity} == {0, 1}:
        return False
    return {A.zone, B.zone} not in ({"centre", "roam"}, {"centre", "ring"}, {"roam", "ring"}, {"centre", "sides"}, {"ring", "sides"}, {"floor", "gravity"})


RULES = [(a, e, b) for a in MACHINES for e in EFFECTS for b in [""] + list(EATERS) if compatible(a, b)]


# ====================================================================== memory + invention
class Memory:
    """what was used in earlier videos: {"videos": n, "rules": {rule: video}, "last": {"o:donut": video, ...}}"""

    def __init__(self, path=None):
        self.path, self.d = path, {}
        if path and os.path.isfile(path):
            try:
                with open(path, encoding="utf-8") as f:
                    self.d = json.load(f)
            except (OSError, ValueError):
                os.replace(path, path + ".broken")                # never lose it silently: keep the damaged copy
        for k, v in (("videos", 0), ("rules", {}), ("last", {})):
            self.d.setdefault(k, v)

    def rest(self, k):
        """how many videos ago this was used (99 = never)"""
        return min(99, self.d["videos"] + 1 - self.d["last"][k]) if k in self.d["last"] else 99

    def used(self, rule):
        return rule in self.d["rules"]

    def add(self, keys):
        """one finished video with these simulation keys"""
        d = self.d
        d["videos"] += 1
        v = d["videos"]
        for k in keys:
            if k.startswith("st|"):                               # a story: never this cast again
                q = k.split("|")
                d["rules"][k] = v
                d["last"]["t:" + q[1]] = v
                for a in "-".join(q[2:]).split("-"):
                    d["last"]["s:" + a] = v
                continue
            if not k.startswith("mix|"):
                d["last"]["k:" + k] = v
                continue
            m = parse(k)
            d["rules"][rule_of(m)] = v
            for t, x in (("a", m["a"]), ("o", m["o"]), ("o", m["o2"]), ("w", m["w"]), ("c", m["c"]), ("ae", m["a"] + m["e"])):
                if x:
                    d["last"][f"{t}:{x}"] = v
        if self.path:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            with open(self.path + ".tmp", "w", encoding="utf-8") as f:
                json.dump(d, f, separators=(",", ":"), sort_keys=True)
            os.replace(self.path + ".tmp", self.path)


def invent(rng, n, mem, taken=()):
    """n new simulations (dicts): never a rule from the memory, never the same machine or object twice in one video."""
    done = [parse(k) for k in taken if k.startswith("mix|")]
    out = []
    while len(out) < n:
        now = done + out
        A, O, W, C = [m["a"] for m in now], [m["o"] for m in now], [m["w"] for m in now], [m["c"] for m in now]
        B, E = [m["b"] for m in now if m["b"]], [m["e"] for m in now]
        pool = [q for q in RULES if not mem.used("+".join(q))]
        if len(pool) < 40:                                        # after thousands of simulations: the oldest rules may return
            pool = sorted(RULES, key=lambda q: mem.d["rules"].get("+".join(q), 0))[:400]
        fresh = [q for q in pool if q[0] not in A] or pool
        left = {}
        for q in pool:                                            # machines with many unused rules come a little more often
            left[q[0]] = left.get(q[0], 0) + 1
        few = min(left.values())
        best = None
        for _ in range(70):
            a, e, b = rng.choice(fresh)
            o = rng.choice(list(OBJECTS))
            shapes = FLOOR if any(MACHINES[q].floor or MACHINES[q].wide for q in (a, b) if q) else SHAPES
            m = dict(a=a, e=e, b=b, o=o, o2="", w=rng.choice(list(WORLDS)), c=rng.choice(shapes))
            if e in ("convert", "race"):
                m["o2"] = rng.choice([x for x in OBJECTS if x != o and not ({x, o} <= {"orange", "pumpkin", "cat", "pizza", "cookie"} or {x, o} <= {"coin", "chick", "smiley", "bee"})])
            if shapes is SHAPES and rng.random() < .5:            # a giant cat full of cats
                if o not in SILHOUETTES:
                    m["o"] = o = rng.choice(SILHOUETTES)
                    if m["o2"] == o:
                        continue
                m["c"] = "o:" + o
            s = min(mem.rest("a:" + a), 6) * .6 + min(mem.rest("o:" + o), 5) * .8 + min(mem.rest("w:" + m["w"]), 3) * .5 + min(mem.rest("ae:" + a + e), 12) * .5
            s += 2.5 * math.log(left[a] / few) if few < 60 else 0
            s += 3 * EFFECTS[e] / .2 - 2.2 * E[-2:].count(e) - 9 * E.count(e) / (len(now) + 4)
            s -= 50 * (o in O) + 6 * (m["o2"] in O) + 5 * W.count(m["w"]) + 4 * C.count(m["c"]) + 4 * B.count(b) + (0 if b else 1.5) + 4 * (b in A[-3:])
            s += rng.random() * 3
            if best is None or s > best[0]:
                best = (s, m)
        out.append(best[1])
    return out


# ====================================================================== the simulation
class Mix(Fill):
    """one invented simulation, built from its key"""
    emoji = "😱"
    thumb_start = 0.12
    glow_gain = 0.16

    def __init__(self, key, seed):
        self.key, self.m = key, parse(key)
        super().__init__(seed)

    def setup(self):
        r, m = self.rng, self.m
        self.shape, self.e = m["c"], m["e"]
        self.giant = self.shape[2:] if self.shape.startswith("o:") else None
        self.V = Vessel(silhouette(self.giant) if self.giant else self.shape, e=0.6)
        self.trk.material(stories.material(m["o"]))
        self.shake = 0.0
        j = int(self.V.sd.argmax())
        self.c0 = np.array([j % (2 * self.V.H), j // (2 * self.V.H)], float) - self.V.H
        if self.shape in ("box", "circle", "hexagon", "octagon", "diamond", "pot", "jar"):
            self.c0[0] = 0.0
        self.R0 = float(self.V.at(self.c0[None])[0][0])
        self.pal = [tuple(int(v) for v in c) for c in PALETTES[int(r.integers(len(PALETTES)))]]
        A, B = MACHINES[m["a"]], MACHINES.get(m["b"])
        g = {A.gravity, B.gravity if B else None} - {None}
        self.weight_on = (1 if 1 in g else 0 if 0 in g else int(r.random() < 0.55))
        self.gdir = 0.0                                           # 0 = down
        self.P = Pile(self.V, (0, 600 * self.weight_on), e=0.6)
        self.P.calm = 2.0
        self.P.min_speed = 0 if self.weight_on else 300
        self.T = float(r.uniform(18, 23))
        self.max_t = self.T + 11
        self.fullness, self._chk, self.eaten, self.last_hit = 0.0, 0.0, 0, 0.0
        self.frame_style = str(r.choice(FRAMES))
        self.frame_col = things.accent(m["w"])
        self.accent = self.frame_col if max(self.frame_col) - min(self.frame_col) > 60 else (255, 214, 40)
        self.looks = self.make_looks()
        tiny = m["o"] == "ball" and not m["o2"] and self.e != "evolve" and r.random() < .5
        self.rb = float(r.uniform(6.8, 8.4) if tiny else r.uniform(15.0, 23.0)) * (self.V.area / 4.4e5) ** 0.4
        self.target = int(self.V.area * 0.93 / (math.pi * self.rb ** 2))
        self.r0 = float(np.clip(self.rb * 2.1, 20, 30))
        self.ma = A(self, self.machine_col(0))
        self.mb = B(self, self.machine_col(1)) if B else None
        self.machines = [q for q in (self.ma, self.mb) if q]
        self.place()
        self.words()

    # ------------------------------------------------ looks: tag -> (object, colour)
    def make_looks(self):
        m = self.m
        one = lambda o, k: (o, OBJECTS[o][2] or self.pal[k % len(self.pal)])                      # noqa: E731
        if self.e == "evolve":
            ch = [c for c in CHAINS if c[0] == m["o"]]
            ch = list(ch[0]) if ch else [m["o"]] + [o for o in CHAINS[int(self.rng.integers(len(CHAINS)))] if o != m["o"]][:2]
            self.chain = ch
            return [one(o, k) for k, o in enumerate(ch)]
        if m["o2"]:
            a = one(m["o"], 0)
            b = one(m["o2"], 1)
            k = 2
            while sum(abs(x - y) for x, y in zip(a[1], b[1])) < 170 and k < 7 and (OBJECTS[m["o"]][2] is None or OBJECTS[m["o2"]][2] is None):
                a, b = one(m["o"], k), one(m["o2"], k + 1) if OBJECTS[m["o"]][2] else b
                k += 1
            return [a, b]
        if OBJECTS[m["o"]][2]:
            return [one(m["o"], 0)]
        return [(m["o"], c) for c in self.pal]

    def machine_col(self, k):
        c = [(255, 60, 70), (60, 235, 255), (255, 90, 230), (150, 255, 60), (255, 190, 30)]
        return c[(int(self.seed) + k * 2) % 5]

    def names(self, k=0):
        o = self.m["o"] if k == 0 else self.m["o2"]
        return OBJECTS[o][0], OBJECTS[o][1]

    # ------------------------------------------------ start
    def free_spots(self, n, rad):
        """n random places inside the container, not inside a machine"""
        out = []
        cov = [q for x in self.machines for q in x.cover()]
        for _ in range(60 * n):
            p = self.rng.uniform(-425, 425, 2)
            if self.V.at(p[None])[0][0] > rad and all(math.hypot(p[0] - x, p[1] - y) > q + rad for x, y, q in cov):
                out.append(p)
                if len(out) == n:
                    break
        return np.array(out if out else [self.c0])

    def place(self):
        r, P = self.rng, self.P
        if self.e == "convert":                                   # the container is full from the start; one is different
            cov = sum(math.pi * q * q for x in self.machines for _, _, q in x.cover()[:1])
            self.N = max(60, int((self.V.area - cov) * 0.86 / (math.pi * self.rb ** 2)))
            P.add(self.free_spots(self.N, self.rb), [0, 0], self.rb * r.uniform(0.94, 1.06), self.looks[0][1], 0)
            self.N = len(P)
            g, P.g = P.g, np.zeros(2)
            for _ in range(70):
                P.step(1 / 120)
                P.v *= 0.6
            P.g = g
            P.v[:] = 0
            j = int(np.argmin(np.hypot(*(P.x - (self.ma.aim() if self.ma.aim() is not None else self.c0)).T)))
            P.tag[j], P.r[j] = 1, self.rb * 1.25
            P.buoy, P.calm, P.min_speed = 0.5, 1.0, 0
            return
        if self.e == "grow":
            self.N = int(r.integers(16, 42))
            p = self.free_spots(self.N, 14)
            self.N = len(p)
            P.add(p, r.normal(0, 160, p.shape), 11, (255, 255, 255), r.integers(0, len(self.looks), self.N))
            self.a0 = float((P.r ** 2).sum() * math.pi)
            return
        n = 2 if self.e == "race" else 1
        if self.m["a"] == "crash":                               # a crash needs two
            n = 4
        self.n0 = n
        a = self.ma.aim()
        p = self.free_spots(40, self.r0 + 4)
        if a is not None:
            p = p[np.argsort(np.hypot(*(p - a).T))]
        for k in range(n):
            q = p[min(len(p) - 1, 3 + k * 4)]
            b = r.uniform(0, 6.28)
            P.add(q, [300 * math.cos(b), 300 * math.sin(b)], self.r0, (255, 255, 255), k % 2 if self.e == "race" else 0, 0.35)

    # ------------------------------------------------ words
    def words(self):
        r, m = self.rng, self.m
        one, many = self.names()
        box, when = f"giant {OBJECTS[self.giant][0]}" if self.giant else NICE[self.shape], self.ma.when
        k = {"x2": 2, "x3": 3, "x4": 4}.get(self.e, 2)
        self.k = k
        end = f"But {EATERS[m['b']]}" if m["b"] else str(r.choice([f"Can they *FILL* the {box}?", f"until the {box} is *FULL*", f"How many *FIT* in the {box}?"]))
        if self.e in ("x2", "x3", "x4"):
            self.hook = str(r.choice([f"{when} turns 1 {one} into *{NUM[k]}*", f"{when} = *x{k}* {many}"])) + "\n" + end
        elif self.e == "convert":
            o = self.names(1)
            self.hook = f"{when} turns {many} into *{o[1].upper()}*\n" + (end.replace("them", "them back") if m["b"] and "eats" not in end else "Can they take *OVER*?" if not m["b"] else end)
            if m["b"]:
                self.hook = f"{when} turns {many} into *{o[1].upper()}*\nThe *{self.mb.name}* turns them back"
        elif self.e == "grow":
            self.hook = f"{when} makes the {many} *BIGGER*\n" + (f"The *{self.mb.name}* makes them small again" if self.mb else end)
        elif self.e == "evolve":
            c = [OBJECTS[o][0] for o in self.chain]
            self.hook = f"{when} makes *TWO* of the next\n{c[0]} > {c[1]} > {c[2]}"
        else:
            self.hook = f"{many.upper()} vs *{self.names(1)[1].upper()}*\n{when} copies one"

    def count(self):
        return len(self.P)

    def counter(self):
        P, (one, many) = self.P, self.names()
        if self.e == "convert":
            return f"{self.names(1)[1].capitalize()}\n*{int((P.tag == 1).sum()):,}*\nof {self.N:,}"
        if self.e == "grow":
            return f"Full\n*{min(100, 100 * self.fullness):.0f}%*"
        if self.e == "race":
            q = np.bincount(P.tag, minlength=2)
            return f"{many.capitalize()}\n*{q[0]:,}*\n{self.names(1)[1].capitalize()}\n*{q[1]:,}*"
        n = f"{(many if len(P) != 1 else one).capitalize()}\n*{len(P):,}*" if self.e != "evolve" else f"Total\n*{len(P):,}*"
        return n + (f"\nLost: {self.eaten:,}" if self.mb else "")

    def thumb_words(self):
        P, (one, many) = self.P, self.names()
        if self.e == "convert":
            o = self.names(1)
            return f"{self.N:,} {many.upper()}", f"{int((P.tag == 1).sum()):,} {o[1].upper()}"
        if self.e == "grow":
            return f"TINY {many.upper()}", f"GIANT {many.upper()}"
        if self.e == "race":
            q = np.bincount(P.tag, minlength=2)
            return f"{self.n0 // 2} VS {self.n0 // 2}", f"{q.max():,} {self.names(int(q[1] > q[0]))[1].upper()}"
        a = f"{self.n0} {(one if self.n0 == 1 else many).upper()}"
        return a, f"{len(P):,} {many.upper()}" if self.e != "evolve" else f"{len(P):,} MORE"

    def info(self):
        n, (one, many) = len(self.P), self.names()
        M, O, OS = self.ma.name.title().replace("Ufo", "UFO"), one.title(), many.title()
        if self.e == "convert":
            self.headline = f"{M} Turns {self.N:,} {OS} Into {self.names(1)[1].title()}"
        elif self.e == "grow":
            self.headline = f"{self.N} {OS} Grow Until It Is Full"
        elif self.e == "race":
            self.headline = f"{OS} vs {self.names(1)[1].title()}: {n:,} Copies"
        elif self.mb:
            self.headline = f"1 {O} vs A {self.mb.name.title()}: {n:,} {OS}".replace("Ufo", "UFO")
        else:
            self.headline = f"{M} Turns 1 {O} Into {n:,}"
        d = super(Fill, self).info()
        d["thumb"] = d.get("thumb_after", "FULL")
        return d

    # ------------------------------------------------ rules
    def allowed(self):
        return 3.0 * self.target ** min(1.0, 1.03 * self.t / self.T) + 2

    def split(self, idx, k=2, kick=190, cool=0.3, up=0.0):
        P, r = self.P, self.rng
        idx = np.unique(idx)
        idx = idx[P.cool[idx] <= 0]
        plan = self.target ** min(1.0, self.t / self.T)
        if len(idx) and len(P) < 0.7 * plan:                      # too slow: the hit also reaches the neighbours
            d = np.hypot(*(P.x - P.x[idx[0]]).T) + 1e4 * (P.cool > 0.12)
            idx = np.unique(np.concatenate([idx, np.argsort(d)[: max(1, int(0.45 * min(len(P), plan - len(P))))]]))
        if self.e == "race" and len(idx):                         # the weaker side fights back
            q = np.bincount(P.tag, minlength=2)
            if q.min() < 0.36 * q.sum():
                z = np.nonzero((P.tag == int(q.argmin())) & (P.cool <= 0.12))[0]
                idx = np.unique(np.concatenate([idx[P.tag[idx] == int(q.argmin())], self.rng.permutation(z)[: 1 + len(z) // 2]]))
        room = int(min(self.target * 1.35, self.allowed()) - len(P)) // (k - 1)
        if room <= 0 or not len(idx):
            return 0
        if len(idx) > room:
            idx = r.choice(idx, room, replace=False)
        rad = self.radius()
        rep = np.repeat(idx, k - 1)
        a = r.uniform(0, 2 * math.pi, len(rep))
        d = np.stack([np.cos(a), np.sin(a)], 1)
        if self.e == "evolve":
            P.tag[idx] = np.minimum(P.tag[idx] + 1, len(self.looks) - 1) if len(P) > 40 else (P.tag[idx] + 1) % len(self.looks)
            if len(P) > 40:                                       # keep all three kinds in the picture
                P.tag[idx] = r.integers(0, len(self.looks), len(idx))
            tag = P.tag[rep]
        elif self.e == "race":
            tag = P.tag[rep]
        else:
            tag = r.integers(0, len(self.looks), len(rep))
        P.r[idx] = np.minimum(P.r[idx], rad)
        P.v[idx] += r.normal(0, kick * 0.5, (len(idx), 2))
        P.add(P.x[rep] + d * rad * 1.05, P.v[rep] * 0.6 + d * kick, rad, (255, 255, 255), tag, cool * r.uniform(0.8, 1.3, len(rep)))
        P.cool[idx] = cool
        self.hit_fx(idx, math.log(max(1, len(P))) / math.log(self.target))
        return len(rep)

    def hit_fx(self, idx, level):
        P, q = self.P, idx[0]
        self.last_hit = self.t
        x = float(P.x[q, 0])
        self.note(x, 0.65, self.trk.mel.level(level))
        if self.rng.random() < 0.3:
            self.sound(self.ma.noise if self.ma.noise != "boom" else "pop", x, 0.28)
        if len(P) < 400 or self.rng.random() < 0.2:
            c = self.looks[int(P.tag[q]) % len(self.looks)][1]
            self.fx.burst(P.x[idx[:3]].repeat(5, 0), c, speed=270, r=3, life=0.4, rng=self.rng)

    def effect(self, idx):
        P = self.P
        idx = np.unique(idx)
        if self.e == "convert":
            idx = idx[(P.tag[idx] == 0) & (P.cool[idx] <= 0)]
            n = int((P.tag == 1).sum())
            u = min(1.0, self.t / self.T)
            room = int(1.6 * self.N ** u + 1) - n
            if n < 0.75 * self.N ** u and len(P.pairs):           # it spreads by touch
                pr = P.pairs
                q = np.concatenate([pr[(P.tag[pr[:, 0]] == 1) & (P.tag[pr[:, 1]] == 0)][:, 1], pr[(P.tag[pr[:, 1]] == 1) & (P.tag[pr[:, 0]] == 0)][:, 0]])
                idx = np.unique(np.concatenate([idx, q]))
            if room > 0 and len(idx):
                idx = self.rng.permutation(idx)[:max(1, min(room, 1 + self.N // 60))]
                P.tag[idx], P.cool[idx] = 1, 0.4
                P.v[idx] += self.rng.normal(0, 120, (len(idx), 2))
                self.hit_fx(idx, (n / self.N) ** 0.6)
        elif self.e == "grow":
            idx = idx[P.cool[idx] <= 0]
            u = min(1.0, self.t / self.T)
            cap = self.a0 * (self.V.area * 0.86 / self.a0) ** u * 1.25
            if len(idx) and (P.r ** 2).sum() * math.pi < cap:
                n = 3 if (P.r ** 2).sum() * math.pi > 0.6 * cap else 3 + self.N // 2
                if n > 3:                                         # too slow: the neighbours grow with them
                    idx = np.unique(np.concatenate([idx, np.argsort(np.hypot(*(P.x - P.x[idx[0]]).T))[:n]]))
                idx = idx[np.argsort(P.r[idx])][:n]               # the small ones first: they stay similar
                self.want[idx] = np.minimum(self.want[idx] * 1.26, 1.25 * math.sqrt(self.V.area * 0.9 / (math.pi * self.N)))
                P.cool[idx] = 0.25
                self.hit_fx(idx, u)
        else:
            self.split(idx, self.k)

    def enemy(self, idx):
        P = self.P
        idx = np.unique(idx)
        idx = idx[P.cool[idx] <= 0]
        if not len(idx) or self.t < 2.5 or self.t > 0.9 * self.T:
            return
        self.quota = min(3.0, getattr(self, "quota", 0.0))
        if self.e == "convert":
            idx = idx[P.tag[idx] == 1][: int(self.quota)]
            if len(idx) and (P.tag == 1).sum() > 8:
                P.tag[idx], P.cool[idx] = 0, 0.8
                self.quota -= len(idx)
                self.eaten += len(idx)
            return
        if self.e == "grow":
            idx = idx[self.want[idx] > max(18, 0.9 * self.want.mean())][: int(self.quota)]
            if len(idx):
                self.want[idx] *= 0.78
                P.cool[idx] = 0.8
                self.quota -= len(idx)
                self.sound("pop", float(P.x[idx[0], 0]), 0.4)
            return
        if self.e == "race":                                      # only the stronger side loses
            idx = idx[P.tag[idx] == int(np.bincount(P.tag, minlength=2).argmax())]
        idx = idx[: int(self.quota)]
        if not len(idx) or len(P) < 14:
            return
        self.quota -= len(idx)
        self.eaten += len(idx)
        for q in idx:
            c = self.looks[int(P.tag[q]) % len(self.looks)][1]
            self.fx.burst(P.x[q], c, n=9, speed=300, r=4, life=0.45, rng=self.rng, spread=P.r[q] * 0.4)
        self.sound("pop", float(P.x[idx[0], 0]), 0.45)
        keep = np.ones(len(P), bool)
        keep[idx] = False
        P.keep(keep)

    def cover_full(self):
        P = self.P
        cov = [q for x in self.machines for q in x.cover()]
        x = np.vstack([P.x, [(a, b) for a, b, _ in cov]]) if cov else P.x
        return self.V.full(x, np.concatenate([P.r, [c * 0.95 for _, _, c in cov]]) if cov else P.r)

    def update(self, dt):
        P = self.P
        if not self.live:
            P.v *= max(0.0, 1 - 4 * dt)
            for b in P.bodies:
                b.vel = np.zeros(2)
                if hasattr(b, "omega"):
                    b.omega *= max(0.0, 1 - 2 * dt)
            P.g = np.zeros(2)
            P.step(dt)
            return
        hits = P.step(dt)
        self.knocks(hits)
        if self.e == "grow" and not hasattr(self, "want"):
            self.want = P.r.copy()
        self.quota = getattr(self, "quota", 0.0) + dt * 0.22 * (len(P) if self.e != "convert" else (P.tag == 1).sum())
        g = 600 * self.weight_on * (1 - 0.8 * min(1.0, self.fullness if self.e != "convert" else 0.6))
        if self.e == "convert":                                   # slow stirring
            self_g = 90
            P.g = self_g * np.array([math.sin(self.t * 0.8), math.cos(self.t * 0.8)])
        else:
            P.g = g * np.array([math.sin(self.gdir), math.cos(self.gdir)])
        if not self.weight_on:
            P.min_speed = 300 * max(0.0, 1 - 1.4 * self.fullness) * (self.e != "convert")
        n0 = len(P)
        i = self.ma.update(dt, hits)
        self.effect(i if len(i) else np.zeros(0, int))
        if self.mb:
            j = self.mb.update(dt, hits if len(P) >= n0 else [])
            if len(j):
                self.enemy(j[j < len(P)])
        slow = self.t - self.last_hit > 0.8 or (self.e not in ("convert", "grow") and self.behind())
        a = self.ma.aim()
        if slow and a is not None and self.e != "convert":       # drift towards the machine so that the story goes on
            d = a - P.x
            q = np.hypot(d[:, 0], d[:, 1]) + 1
            f = max(0.0, 1 - 2 * self.fullness)
            P.v += (P.cool <= 0)[:, None] * (d / q[:, None] * 1500 * dt * max(0.1, 1 - self.fullness) + (d / q[:, None] * 420 - P.v) * min(1, 5 * dt) * f)
        if self.e == "grow":
            P.r += (self.want - P.r) * min(1, 9 * dt)
        elif self.e == "convert":
            w = self.rb * np.where(P.tag == 1, 1.08, 1.0)
            P.r += (w - P.r) * min(1, 8 * dt)
        else:
            P.r += (np.minimum(P.r, self.radius()) - P.r) * min(1.0, 3 * dt)
        self._chk -= dt
        if self._chk > 0:
            return
        self._chk = 0.15
        if self.e == "convert":
            n = int((P.tag == 1).sum())
            if self.t > self.T + 1:                               # the last ones
                z = np.nonzero(P.tag == 0)[0]
                P.tag[self.rng.permutation(z)[: 2 + self.N // 25]] = 1
            self.fullness = self.cover_full() if n >= self.N - 2 else 0.6
            if n >= self.N:
                self.finish(f"*ALL {self.N:,}* {self.names(1)[1].upper()}!")
            return
        self.fullness = self.cover_full()
        if self.fullness > 0.972:
            return self.the_end()
        if self.t > self.T:                                       # close the last gaps
            if self.e == "grow":
                self.want += 0.02 * self.want + 0.05 * (self.want.max() - self.want)
            else:
                if len(P) < self.target * 1.3:
                    P.cool[:] = np.minimum(P.cool, 0)
                    free = np.nonzero(P.nc < 5)[0] if len(P.nc) == len(P) else np.arange(len(P))
                    self.split(self.rng.permutation(free)[: 12 + len(P) // 8], 2, cool=0.3)
                self.rb = min(self.rb * 1.01, 24)
                P.r = np.maximum(P.r, self.rb)

    def the_end(self):
        P = self.P
        if self.e == "grow":
            self.finish("*100%* FULL!")
        elif self.e == "race":
            q = np.bincount(P.tag, minlength=2)
            self.finish(f"*{self.names(int(q[1] > q[0]))[1].upper()}* WIN!" if q[0] != q[1] else "A *DRAW!*")
        elif self.e == "evolve":
            self.finish(f"*{len(P):,}* - FULL!")
        else:
            self.finish(f"*{len(P):,}* {self.names()[1].upper()}!")

    def timeout(self):
        if self.e == "convert":
            self.P.tag[:] = 1
            self.finish(f"*ALL {self.N:,}* {self.names(1)[1].upper()}!")
        else:
            self.the_end()

    # ------------------------------------------------ picture
    def draw(self, cv):
        if getattr(cv, "world", None) is not self:                # paint the world once for this canvas
            L = cv.L
            cv.world = self
            bg = things.world(self.m["w"], L.W, L.H, self.seed)
            dim = .10 if self.seed % 3 else .42                  # mostly a black stage: the objects shine
            np.copyto(cv.img, cv2.convertScaleAbs(bg, alpha=dim))
            q = cv.img.copy()
            cv.poly(self.V.pts, (8, 10, 18), fill=True)
            m = (cv.img != q).any(2)
            if self.giant:                                        # the giant is faintly visible inside
                c = OBJECTS[self.giant][2] or self.looks[0][1]
                cv.poly(self.V.pts, tuple(int(v * .13) + 5 for v in c), fill=True)
            cv.img[m] = (q[m] * 0.22 + cv.img[m] * 0.78).astype(np.uint8)
            cv.bg = cv.img.copy()
        for q in self.machines:
            if hasattr(q, "draw_top"):
                q.draw(cv)
        P, s = self.P, cv.L.s
        if self.rb < 9.5 and self.m["o"] == "ball" and not self.m["o2"]:
            col = np.array([c for _, c in self.looks], np.uint8)[P.tag % len(self.looks)]
            cv.circles(P.x, P.r, col)
        else:
            ang = P.x[:, 0] / np.maximum(8, P.r) + P.x[:, 1] * 0.01
            for k in range(len(P)):
                o, c = self.looks[int(P.tag[k]) % len(self.looks)]
                cv.sprite(things.sprite(o, P.r[k] * 2.16 * s, c, ang[k]), P.x[k])
        for q in self.machines:
            (q.draw_top if hasattr(q, "draw_top") else q.draw)(cv)
        self.draw_frame(cv)

    def draw_frame(self, cv):
        p, c, st = self.V.pts, self.frame_col, self.frame_style
        dark = tuple(int(v * 0.3) for v in c)
        if st == "wood":
            cv.poly(p, (70, 40, 20), 20)
            cv.poly(p, (186, 118, 60), 13)
            cv.poly(p, (226, 164, 98), 3)
        elif st == "gold":
            cv.poly(p, (96, 62, 8), 18)
            cv.poly(p, (245, 186, 40), 11)
            cv.poly(p, (255, 240, 170), 3)
        elif st == "steel":
            cv.poly(p, (40, 44, 56), 20)
            cv.poly(p, (150, 158, 176), 12)
        elif st == "double":
            cv.poly(p, c, 18)
            cv.poly(p, (8, 10, 18), 8)
        else:
            cv.poly(p, dark, 17)
            cv.poly(p, c, 8)
        if st in ("stripes", "rope", "dots", "steel"):
            if not hasattr(self, "ring"):                         # evenly spaced points along the outline
                q = np.vstack([p, p[:1]])
                L = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(q, axis=0).T))])
                n = int(L[-1] / 26) // 2 * 2
                t = np.linspace(0, L[-1], n + 1)
                self.ring = np.stack([np.interp(t, L, q[:, 0]), np.interp(t, L, q[:, 1])], 1)
            R = self.ring
            for k in range(len(R) - 1):
                if st == "stripes" and k % 2 == 0:
                    cv.line(R[k], R[k + 1], (255, 255, 255), 11)
                elif st == "rope":
                    cv.line(R[k], R[k] * 0.55 + R[k + 1] * 0.45, (236, 206, 150), 13)
                elif st == "dots" and k % 2 == 0:
                    cv.circle(R[k], 8, hsv(k / len(R), 0.7, 1.0))
                elif st == "steel" and k % 3 == 0:
                    cv.circle(R[k], 4.5, (58, 62, 76))
