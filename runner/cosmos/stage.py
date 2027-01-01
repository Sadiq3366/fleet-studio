"""The row: many worlds side by side on the black mirror stage. Every video has one real number for every world AND shows it happening:
the worlds turn, balls fall, astronauts jump, moons circle, sparks race. Sizes are made more equal here so that all can be seen; the numbers and the action are true."""
import math

import numpy as np

from cosmos import data as D
from cosmos import ray as R
from cosmos.scenes import FPS, Scene, body, ease, tip

D.METRIC.setdefault("day", ("One turn", "How long is a day?", "hours", 1, "One Day"))
ACT = {"g": "drop", "day": "spin", "jump": "jump", "kg": "jump", "v": "spark", "esc": "rocket", "year": "clock", "moons": "moons", "heat": "heat", "temp": "heat"}


def val(k, m):
    return abs(D.A[k]["day"]) if m == "day" and D.A[k].get("day") else None if m == "day" else D.value(k, m)


def text(k, m):
    v = val(k, m)
    if m == "day":
        return f"{v:.1f} hours" if v < 48 else f"{v / 24:.1f} days"
    if m in ("v", "esc"):
        return f"{v * 3600:,.0f} km/h"
    return D.show(v, D.METRIC[m][3], D.METRIC[m][2])


class Row(Scene):
    late = False

    def __init__(self, keys, metric, look, title, rng, leg=4.6):
        keys = sorted([k for k in keys if val(k, metric) is not None], key=lambda k: (val(k, metric), k))
        if rng.random() < .5:
            keys = keys[::-1]
        self.m, self.act, self.leg, n = metric, ACT.get(metric), leg, len(keys)
        star = D.A[keys[0]]["kind"] == "star"
        self.r = [float(np.clip((D.A[k]["km"] / (1.39e6 if star else 12756)) ** (.16 if star else .27), .58, 1.55)) for k in keys]
        self.x = [0.0]
        side = 1.15 if self.act in ("drop", "jump", "clock", "rocket") else .42       # room for the action beside each world
        for i in range(1, n):
            a, b = [self.r[j] * {"saturn": 1.9, "uranus": 1.25}.get(keys[j], 1.0) for j in (i - 1, i)]
            self.x.append(self.x[-1] + a + b + side)
        full = (self.x[-1] + 3.4) / 9.0                      # first a look at the whole row (or at its strongest end)
        w = min(3.0, max(1.5, full))
        c = self.x[-1] / 2 if full <= 3.0 else self.x[-1] - 9.0 * w / 2 + 1.7
        P, t = [(0.0, c, w * 1.04), (2.6, c, w)], 5.6
        self.t = []
        for i in range(n):
            self.t.append(t)
            P += [(t, self.x[i] + .1, 1.30), (t + leg * .42, self.x[i] + .4, 1.26)]
            t += leg
            if i % 7 == 6 and i < n - 3:                     # a wide shot of the last seven
                c = (self.x[i] + self.x[i - 6]) / 2
                w = max(2.3, (self.x[i] - self.x[i - 6] + 3) / 9.0)
                P += [(t, c, w), (t + 2.8, c + .5, w)]
                t += 4.6
        c = (self.x[-1] + self.x[max(0, n - 8)]) / 2
        w = max(2.4, (self.x[-1] - self.x[max(0, n - 8)] + 3) / 9.0)
        P += [(t, c, w), (t + 4, c - .8, w)]
        self.P = P
        super().__init__(keys, look, title, t + 4)
        self.side, self.low = rng.choice((-1, 1)), rng.uniform(1.3, 2.2)
        self.spin = [rng.uniform(0, 360) if k != "earth" else 215 for k in keys]
        for i, k in enumerate(keys):
            self.say(max(0, self.t[i] - .1) * FPS, "voice", k)

    def at(self, f):
        t, i = f / FPS, 0
        while i < len(self.P) - 2 and t >= self.P[i + 1][0]:
            i += 1
        (t0, a, b), (t1, c, d) = self.P[i], self.P[i + 1]
        u = float(np.clip((t - t0) / (t1 - t0), 0, 1))
        e = u if abs(c - a) < .8 and abs(d - b) < .1 else float(ease(u))
        return a + (c - a) * e, b + (d - b) * e

    def frame(self, f):
        t, (x0, L), s, B = f / FPS, self.at(f), self.side, []
        put = lambda x, y, z, r, c=(.9, .9, .92), kind=R.METAL, p=1.0: B.append(R.ball((s * (x - x0) / L, y / L, z / L), r / L, None, kind, color=c, power=p))      # noqa: E731
        for i, (k, x, r) in enumerate(zip(self.keys, self.x, self.r)):
            if abs(x - x0) / L > 13:
                continue
            q = D.A[k]
            turn = t * 15.0 / q["day"] * 24 if self.act == "spin" else t * 6               # one second = one hour
            B.append(body(k, (s * (x - x0) / L, 0, r * (1.12 if k == "saturn" else 1) / L), r / L, self.spin[i] + turn, 12 if k == "saturn" else None, lean=8 if k == "saturn" else 0))
            e, v = x + r * (1.9 if k == "saturn" else 1) + .48, val(k, self.m)
            if self.act == "drop":                           # a ball falls from 10 m (one unit = 4 m), again and again
                T = math.sqrt(20 / q["g"])
                u = (t + .37 * i) % (T + 1.0)
                put(e, -.5, .17 + 2.5 * max(0.0, 1 - (u / T) ** 2), .17, (1, .78, .30))
            elif self.act == "jump":                         # the same jump everywhere: 0.5 m on Earth (one unit = 2 m)
                g = q["g"]
                up = math.sqrt(2 * 9.8 * .5)
                u = (t + .31 * i) % (2 * up / g + .9)
                h = max(0.0, up * u - g * u * u / 2) / 2.0
                B.append(body("astronaut", (s * (e - x0) / L, -.6 / L, (.42 + h) / L), .42 / L, 0))
            elif self.act == "spark":                        # all sparks run on the same way, each with the true speed of its world
                w = 3.4
                u = (t * v / 30 * 1.5 + .4 * i) % w
                put(x - w / 2 + u, -r - .35, .12, .11, (1, .72, .25), R.GLOW, 2.2)
                put(x - w / 2 + u - .16, -r - .35, .12, .08, (1, .40, .10), R.GLOW, 1.2)
            elif self.act == "rocket":                       # a spark goes up with the speed it needs to leave
                u = (t * v / 11.2 * 1.3 + .5 * i) % 4.2
                put(e, -.4, .1 + u, .07, (1, .72, .25), R.GLOW, 2.2)
                put(e, -.4, u, .05, (1, .40, .10), R.GLOW, 1.2)
            elif self.act == "clock":                        # a little Sun: the dot needs the true year of the world. One Earth year = 4 seconds
                a = 2 * math.pi * t / (4.0 * v)
                put(e, -.4, 1.0, .11, (1, .75, .3), R.GLOW, 2.0)
                put(e + .36 * math.cos(a), -.4, 1.0 + .36 * math.sin(a), .06, (.6, .8, 1))
            elif self.act == "moons":                        # as many moons as it really has
                for j in range(int(v)):
                    a, o = 2.4 * j + t * (.5 - .002 * j), r * (1.25 + .5 * ((j * .618) % 1))
                    h = .35 * math.sin(2.4 * j * 1.7)
                    put(x + o * math.cos(a), o * math.sin(a), r + h * r, .035, (.95, .93, .88))
            elif self.act == "heat" and q["kind"] != "star":
                w = float(np.clip((v + 230) / 700, 0, 1))
                c = (1, .35, .08) if v > 60 else (.9, .9, .6) if v > -40 else (.2, .5, 1)
                put(x, 0, .02, r * 1.0, c, R.GLOW, .05 + (.35 * w if v > -40 else .10))
        g = self.look["floorcol"]
        m = max(max(g), 1e-6)
        cam = dict(pos=(-s * .4 + .3 * math.sin(t * .2), -9.3, self.low), look=(0, 0, 1.22 / L * 1.2), fov=36)
        if self.tall:
            cam = dict(pos=(0, -9.0, 1.6), look=(0, 0, 1.0), fov=48)
        return dict(balls=B, cam=cam, env=self.env(f, light=(-.50 * s, -.80, .46), floorcol=tuple(.015 + .007 * c / m for c in g), mirror=.42, glow=(0, 0, 0), sky=.10, stars=.20, sun=1.7, fade=45.0))

    def labels(self, f):
        x0, L = self.at(f)
        o = []
        for k, x, r in zip(self.keys, self.x, self.r):
            if abs(x - x0) / L < 9:
                o.append(dict(p=(self.side * (x - x0) / L, 0, r * 2.16 / L), size=.47 / L, name=D.A[k]["name"], sub=text(k, self.m), tag="", a=1.0, strong=.74, thin=True))
        return o

    def hud(self, f):
        t = f / FPS
        a = float(np.clip((t - .2) * 2, 0, 1)) if not self.title or t > 2.4 else 0.0
        return [("note", SAYS[self.m])] if a > 0 else []


SAYS = {"g": "Gravity: a ball falls 10 m", "day": "Movement: 1 second = 1 hour", "jump": "The same jump on every world", "kg": "Weight of a 70 kg human", "v": "Speed in orbit", "esc": "Speed to fly away from it",
        "year": "One year: 4 seconds = 1 Earth year", "moons": "Number of moons", "heat": "Temperature", "temp": "Temperature", "rho": "Density", "mass": "Mass", "au": "Distance from the Sun", "holes": "Mass"}


class Show(Scene):
    """one complete video about the same worlds in several scenes on one stage: first their true size, then what they do"""
    late = False

    def __init__(self, keys, metric, look, title, rng, leg=4.0):
        from cosmos.scenes import Size
        side = rng.randrange(10 ** 6)
        import random
        self.sub = [Size(keys, look, title, random.Random(side), leg * .36, leg * .64)]
        self.what = ["km"] + metric.split("+")
        for m in self.what[1:]:
            self.sub.append(Row(keys, m, look, "", random.Random(side + 1), leg))
        self.at0, t, all_ = [], 0, []
        for s in self.sub:
            self.at0.append(t)
            t += s.frames
            all_ += s.keys
        super().__init__(list(dict.fromkeys(all_)), look, title, t / FPS)
        self.leg = leg
        for a, s in zip(self.at0, self.sub):
            self.events += [(e[0] + a / FPS,) + e[1:] for e in s.events]

    def get(self, f):
        i = int(np.searchsorted(self.at0, f, side="right") - 1)
        s = self.sub[i]
        s.tall = self.tall
        return s, f - self.at0[i], i

    def dark(self, f):
        s, g, i = self.get(f)
        return min(1.0, (g + 1) / 14 if i else 1.0, (s.frames - g) / 14 if i < len(self.sub) - 1 else 1.0)

    def frame(self, f):
        s, g, _ = self.get(f)
        return s.frame(g)

    def labels(self, f):
        s, g, _ = self.get(f)
        return s.labels(g)

    def hud(self, f):
        s, g, i = self.get(f)
        return s.hud(g) if i else [("note", "Real size")] if g > 2.4 * FPS else []

    def scenes(self):
        """[(second, name of the scene)]"""
        return [(a / FPS, "Real size" if m == "km" else SAYS[m].split(":")[0]) for a, m in zip(self.at0, self.what)]

    def facts(self):
        return [(D.A[k]["name"], ", ".join([D.big(D.A[k])] + [f"{D.METRIC[m][4].lower()} {text(k, m)}" for m in self.what[1:] if val(k, m) is not None])) for k in self.sub[0].keys]
