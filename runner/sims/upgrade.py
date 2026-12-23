"""Every older scene (hand-made, story, invented) on the approved professional stage.

Upgraded(key, seed, seconds) looks to pro_make.py exactly like a scene of pro.py: one rule, one counter, the shared
layout / font / glow / watermark, glossy balls with trails and only soft plucks on real contacts. Its growth is spread
over the length of the clip. No old banner, coloured text, painted world, screen shake, glass transition or noise survives.
"""
import math
import re

import cv2
import numpy as np

import draw
import make
import mixer
import stories
import style
from notes import Notes
from scenes import plain

BREAK = {"pop", "crush", "shatter", "glassbreak", "chomp", "snap", "boom", "zap", "tok", "clink"}      # real contacts and breaks
RULES = {                                                    # key -> (rule, counter label)
    "grow": ("Every bounce makes the ball bigger", "BOUNCES"), "poly": ("Every bounce adds a side", "SIDES"),
    "press": ("Every crushed ball splits into three", "PIECES"), "sand": ("Every grain finds its place", "GRAINS"),
    "galton": ("Every pin sends the ball left or right", "BALLS"), "war": ("Every hit steals a square", "LEADER"),
    "eater": ("Every ball it eats makes it bigger", "LEFT"), "blades": ("Touch a blade and the ball pops", "ALIVE"),
    "bricks": ("Every broken brick adds a ball", "BRICKS"), "spin": ("Every ball looks for the way out", "ESCAPED"),
    "fill": ("Every second more balls fall in", "BALLS"), "domino": ("One push drops every domino", "FALLEN"),
    "destroy": ("Every hit breaks a block", "DESTROYED"), "levels": ("Every level doubles the balls", "BALLS"),
    "pendulum": ("Every pendulum swings at its own speed", "SWINGS"),
    "saw": ("Every saw hit splits the ball", "BALLS"), "bumper": ("Every bumper hit splits the ball", "BALLS"),
    "laser": ("The laser splits every ball it touches", "BALLS"), "crusher": ("Every crushed ball becomes three", "BALLS"),
    "flip": ("Every flip splits every ball", "BALLS"), "pins": ("Every pin hit makes new balls", "BALLS"),
    "paint": ("Every bounce makes the brush bigger", "PAINTED"), "gears": ("Every new gear turns the next one", "GEARS"),
    "balloon": ("Every pop makes two new balloons", "BALLOONS"), "merge": ("Two alike merge into a bigger one", "MERGES"),
    "cells": ("The fast cell splits twice as often", "CELLS"), "popcorn": ("Every kernel pops and grows", "POPPED"),
    "bands": ("Every band squeezes it tighter", "BANDS"), "wheel": ("Every bump adds more sides", "SIDES"),
    "pour": ("The flow gets faster and faster", "BALLS"), "trillion": ("Every bounce doubles the number", "NUMBER"),
    "layers": ("Every bounce adds a layer", "LAYERS"),
    "st|core": ("Every bounce makes the ball faster", "RINGS LEFT"), "st|shell": ("Every bounce cracks the wall", "CRACKED"),
    "st|stamp": ("Every bounce leaves a copy", "COPIES"), "st|rotor": ("Every hit adds an arm", "ARMS"),
    "st|rainbow": ("One ball hides thousands of balls", "BALLS"), "st|paint": ("Every bounce copies or steals", "PAINTED"),
    "st|race": ("First ball to the finish wins", "LEADER"), "st|chase": ("Every miss makes the hunter faster", "MISSES"),
    "st|mission": ("Every bounce doubles them", "TARGETS"), "st|dig": ("Every hit breaks a block", "BLOCKS LEFT"),
    "st|slice": ("Every cut halves every piece", "PIECES"), "st|sculpture": ("Every hit breaks a piece away", "LEFT"),
    "st|floors": ("Every fall breaks more floors", "BROKEN"), "st|eater": ("Everything it eats makes it bigger", "EATEN"),
    "st|scale": ("Every one adds a little weight", "COUNT"), "st|freeze": ("Escape before the time runs out", "LEFT"),
    "st|blender": ("Every blade hit cuts a piece", "PIECES"), "st|microwave": ("Everything explodes in its own way", "INSIDE"),
    "st|fire": ("Every drop on fire makes another", "BURNING"),
}
# scenes that match the approved look and stay interesting for half a minute; the rest is only made on request
PLUMP = {"saw": 1.25, "crusher": 1.2, "bumper": 1.25}
GOOD = ["layers", "domino", "pour", "balloon", "merge", "laser", "trillion", "cells", "gears", "bumper", "crusher", "saw", "popcorn",
        "flip", "bands", "st|rainbow"]
FAMILY = {"layers": "one", "domino": "chain", "trillion": "one", "gears": "machine", "merge": "merge", "cells": "colors", "popcorn": "pop",
          "balloon": "pop", "bands": "burst", "st|stamp": "one", "st|core": "rings", "st|rotor": "machine", "st|rainbow": "chaos",
          "rings": "rings", "turf": "colors", "split": "split"}
VERB = {"x2": "splits the ball", "x3": "makes three balls", "x4": "makes four balls", "convert": "changes the color",
        "grow": "makes the balls bigger", "evolve": "splits the ball", "race": "copies the ball"}


def glossy(d, col):
    """plain glossy ball picture (the old one had a face)"""
    n = max(4, int(round(d))) + 4
    im = np.zeros((n, n, 4), np.uint8)
    c = (n / 2 - .5) * 16
    rad = (n - 4) / 2 * 16
    cv2.circle(im, (int(c), int(c)), int(rad), (*[int(v) for v in col], 255), -1, cv2.LINE_AA, 4)
    im[..., :3] = [int(v) for v in col]
    cv2.circle(im, (int(c - rad * .3), int(c - rad * .3)), int(rad * .26), (*[int(v * .45 + 140) for v in col], 255), -1, cv2.LINE_AA, 4)
    return im


_actor = stories.actor


def actor(name, size, angle=0.0, flip=False, col=None):
    return glossy(size, col or (255, 225, 70)) if name == "ball" else _actor(name, size, angle, flip, col)


stories.actor = actor


class Pen(draw.Canvas):
    """the drawing commands of the old scenes, drawn on the shared stage"""

    def __init__(self, st):                                  # noqa: super().__init__ would paint a background
        self.st, self.aspect, self.watermark = st, "16:9", ""
        self.L = draw.Layout(style.W, style.H, style.W // 2, style.H // 2, style.S, 0, 50 * style.K, 0, 50 * style.K, 440 * style.K)
        self.img, self.bg = st.full, np.zeros_like(st.full)
        draw.use_inter()

    def circles(self, X, R, COL, outline=None, shine=True):
        n = len(R)
        if not n:
            return
        big = np.asarray(R) * style.S >= 2.2 * style.K
        if big.any():
            self.st.balls(np.asarray(X)[big], np.asarray(R)[big], np.asarray(COL)[big], trail=.5 if n < 1200 else 0)
        if not big.all():
            draw.Canvas.circles(self, np.asarray(X)[~big], np.asarray(R)[~big], np.asarray(COL)[~big], None, False)

    def circle(self, p, r, col, thick=-1):
        if thick < 0 and max(col) < 45:
            if r > 250:
                return
            col = (0, 0, 0)
        draw.Canvas.circle(self, p, r, col, thick)

    def rect(self, x0, y0, x1, y1, col, thick=-1):
        if thick < 0 and max(col) < 45:
            if abs((x1 - x0) * (y1 - y0)) > 60000:
                return
            col = (0, 0, 0)
        draw.Canvas.rect(self, x0, y0, x1, y1, col, thick)

    def poly(self, pts, col, thick=3, closed=True, fill=False):
        if fill and max(col) < 34:                           # the old dark blue backgrounds: pure black now
            return
        draw.Canvas.poly(self, pts, col, thick, closed, fill)

    def sky(self, top, bottom):
        pass

    def begin(self):
        pass


class Upgraded:
    glow = .6

    def __init__(self, key, seed, seconds=35.0, lead=0.5, speed=1.0):
        self.key, self.seed, self.T, self.lead = key, int(seed), float(seconds), float(lead)
        self.climax = self.T - self.lead - style.HOLD
        self.limit = min(58.0, self.climax * 1.5)
        mixer.STYLE = "dark"
        self.sim = s = make.new_sim(key, self.seed)
        self.kind = "|".join(key.split("|")[:2]) if key.startswith("st|") else key.split("|")[0]
        self.speed, self.outside = float(speed), 0
        if np.isscalar(getattr(s, "T", None)) and s.T > 10:
            s.T = max(10.0, (self.climax - 1.5) * self.speed)               # the growth is spread over the whole clip
        s.max_t = self.limit * self.speed
        s.hold = 99.0
        if self.kind in PLUMP:                               # a little bigger balls: the last split and the full arena come together
            s.rb *= PLUMP[self.kind]
            s.cap, s.batch = 1.75, 90
        self.notes = Notes(np.random.default_rng(self.seed))
        self.changes, self._n, self.t, self.done_at = [0.0], 0, 0.0, None
        self.worst_wall, self.pairs_log, self.marks = 0.0, [], []
        self.rule, self.label = self.words()
        style.check_rule(self.rule)
        self.neon()

    def words(self):
        if self.kind == "mix":
            when = plain(self.sim.ma.when).lower().replace("ufo", "UFO")
            return f"{when[0].upper()}{when[1:]} {VERB[self.sim.e]}", {"convert": "CHANGED", "grow": "FULL"}.get(self.sim.e, "BALLS")
        return RULES.get(self.kind) or (" ".join(plain(self.sim.hook).split("\n")[0].split()[:style.MAX_WORDS]), "COUNT")

    def neon(self):
        """thin neon outlines and glossy balls instead of painted frames and pictures"""
        s = self.sim
        line = lambda cv: cv.poly(s.V.pts, draw.hsv(s.hue + self.t * .02, .75), 5)      # noqa: E731
        if hasattr(s, "front"):                              # only the painted frame is replaced: the machine in front of it stays
            mro = [c for c in type(s).__mro__ if "front" in vars(c)]
            own, base = type(s).front, mro[-1]

            def front(cv):
                old = base.front
                base.front = lambda _self, c: line(c)
                try:
                    own(s, cv) if own is not old else line(cv)
                finally:
                    base.front = old
            s.front = front
        if self.kind == "mix":
            s.draw_frame = line
            cols = [draw.hsv(self.sim.hue + k / 6, .85) for k in range(6)]
            two = s.e in ("convert", "race")
            s.looks = [("ball", cols[0]), ("ball", cols[3])] if two else [("ball", c) for c in cols]
            s.rb = min(s.rb, 15.0) if s.e in ("grow", "convert") else s.rb
        if hasattr(s, "ring") and callable(s.ring):
            s.ring = lambda cv, R=395, col=None, w=7: cv.circle((0, 0), R + 3, col or draw.hsv(s.hue + self.t * .02, .75), 5)
        burst = s.fx.burst

        def marked(p, col, *a, **k):
            q = np.atleast_2d(np.asarray(p, float))[0]
            if np.ndim(col) == 1 and len(self.marks) < 3:
                self.marks.append((q, 6.0, np.array(col, float), 26))
            return burst(p, col, *a, **k)
        s.fx.burst = marked

    # ------------------------------------------------ running
    @property
    def live(self):
        return self.done_at is None

    def progress(self):
        return min(1.0, self.t / max(1.0, self.climax))

    def frame(self, dt):
        s = self.sim
        if not self.live and self.t - self.done_at > .75:
            self.t += dt
            return
        s.frame(dt * self.speed)
        P, V = getattr(s, "P", None), getattr(s, "V", None)
        if P is not None and hasattr(V, "touch") and hasattr(P, "r") and len(P):      # nobody is born or pushed outside the wall
            for _ in range(12):
                m, n, d = V.touch(P.x, P.r)
                if not len(m) or d.max() < .3:
                    break
                P.x[m] += n * d[:, None]
        self.t += dt
        for ev in s.trk.ev[self._n:]:                        # what was heard before, as plucks; no whoosh, beep or fanfare
            t, typ, what, gain, pan = ev[:5]
            if typ == "s" and (what not in BREAK or not self.live):
                continue
            self.notes.hit(self.t, pan * 500, .35 + .5 * min(1, gain), self.progress(), big=typ == "s")
        self._n = len(s.trk.ev)
        n = self.number()
        if self.live and n != getattr(self, "_last", None):
            self.changes.append(self.t)
        self._last = n
        if self.live and (s.done_at is not None or self.t >= self.limit):
            self.done_at = self.t
        s.shake = 0.0

    def audit(self):
        P, V = getattr(self.sim, "P", None), getattr(self.sim, "V", None)
        if P is not None and V is not None and hasattr(V, "at") and len(P) and self.kind not in ("st|blender",):
            self.worst_wall = max(self.worst_wall, float((P.r - V.at(P.x)[0]).max()))

    def number(self):
        s, k = self.sim, self.kind
        if k == "domino":
            c = plain(s.counter())
            return (re.findall(r"[\d,.]+%?", c) or ["0"])[0]
        c = s.counter()
        if k == "trillion":
            v = 2 ** s.n
            for lim, u in ((10 ** 15, "Q"), (10 ** 12, "T"), (10 ** 9, "B"), (10 ** 6, "M")):
                if v >= lim:
                    return f"{v / lim:.3g}{u}"
            return f"{v:,}"
        if k == "levels":
            return re.findall(r"\*([^*]+)\*", c)[1]
        if k == "grow":
            return re.findall(r"\*([^*]+)\*", c)[0]
        if k == "st|race" or k == "war":
            return re.findall(r"\*([^*]+)\*|\}([^{]+)\{\}", c)[0][0 if k == "st|race" else 1].upper()
        if k == "mix" and s.e == "race":
            return f"{len(s.P):,}"
        if k == "cells":
            return f"{len(s.P):,}"
        if k == "mix" and s.e == "grow" and not self.live:
            return "100%"
        got = re.findall(r"\*([^*]+)\*", c) or re.findall(r"\}([^{]+)\{\}", c)
        return got[0] if got else "0"

    def draw(self, st, dt):
        s = self.sim
        if not hasattr(self, "pen") or self.pen.st is not st:
            self.pen = Pen(st)
            self.pen.world = s
        if self.kind == "mix":                               # the same glossy balls as in the approved scenes
            keep = s.rb, s.m
            s.rb, s.m = 0.0, {**s.m, "o": "ball", "o2": ""}
            s.draw(self.pen)
            s.rb, s.m = keep
        else:
            s.draw(self.pen)
        self.looks_n = getattr(self, "looks_n", 0) + 1
        if self.looks_n % 10 == 1:                           # is anything outside the arena column? (six times a second)
            im = st.full[::style.K, ::style.K]
            m, e = int(style.BASE_H / 2 - 440 * style.S1), style.EDGE_X // style.K - 45
            self.outside = max(self.outside, *(int((q.max(2) > 90).sum()) for q in (im[:m], im[-m:], im[:, :e], im[:, -e:])))
        f = s.fx
        if len(f.life):
            k = np.clip(f.life / f.max, 0, 1)
            V = getattr(s, "V", None)                        # sparks never leave the arena
            inside = V.at(f.x)[0] > 0 if hasattr(V, "at") else np.hypot(*f.x.T) < 396
            f_x = np.where(inside[:, None], f.x, 9999.0)
            for p, r, c in zip(f_x[:400], (f.r * (.4 + .6 * k))[:400], (f.col * k[:, None])[:400]):
                if p[0] < 9000:
                    st.disc(p, r, c)
        for p, r, c, size in self.marks:
            st.flash(p, r, c, size)
        self.marks = []
        st.draw_flashes(dt)


def candidates(rng, n, used):
    """n invented scenes (machine + rule + arena) that no earlier video has shown, all with glossy balls"""
    out, seen = [], set()
    mem = mixer.Memory(None)
    for m in mixer.invent(rng, min(90, n * 7), mem):
        if m["a"] in seen or m["a"] in ("wall", "meteor", "comet") or m["e"] in ("evolve",):
            continue
        two = m["e"] in ("convert", "race")
        q = {**m, "b": "", "o": "ball", "o2": "ball" if two else "", "w": "space",
             "c": m["c"] if not m["c"].startswith("o:") else rng.choice(["circle", "hexagon", "octagon", "box"])}
        k = mixer.key_of(q)
        if k in used:
            continue
        seen.add(m["a"])
        out.append(k)
        if len(out) == n:
            break
    return out


def family(key):
    k = "|".join(key.split("|")[:2]) if key.startswith("st|") else key.split("|")[0]
    if k == "mix":
        return "mix-" + key.split("|")[2]
    return FAMILY.get(k, "fill")
