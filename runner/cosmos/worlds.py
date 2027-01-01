"""Three kinds of scenes about one place: Close (fly around one world), Deep (down to the center of a world that is cut open),
Stand (on the ground of another world, its real sky above). Sizes in the sky and all numbers come from data.py and the tables here."""
import math

import numpy as np

from cosmos import data as D
from cosmos import ray as R
from cosmos.scenes import FPS, Scene, body, ease, reach

# The inside of worlds. layers: (name, depth in km where it begins, text, colour, light, grain); stops: places on the way down.
# Sources: Earth: seismology (inner core 1,216-1,221 km, core 3,480-3,486 km radius); Mars: NASA InSight (core 1,830 km radius, crust 20-37 km);
# Moon: NASA 2011 (inner core 240, fluid core 330, soft layer 480 km radius); Mercury: gravity study 2012 (core 2,020 km radius);
# Sun: NASA Marshall (core to 25 %, radiative zone to 70 % of the radius)
IRON, MELT = (.80, .60, .30), (.80, .30, .04)
INSIDE = {
    "earth": dict(layers=[("Crust", 0, "", (.30, .22, .16), 0, .5), ("Upper mantle", 35, "~35 km", (.62, .20, .06), .05, .5), ("Lower mantle", 660, "~660 km", (.75, .17, .03), .25, .5),
                          ("Liquid outer core", 2890, "~2,890 km", MELT, .50, .5), ("Solid inner core", 5150, "~5,150 km", IRON, .75, .3)],
                  stops=[("Deepest mine", 4.0, "~4 km"), ("Mariana Trench", 10.9, "~10.9 km"), ("Deepest hole ever drilled", 12.262, "12.262 km")], end="6,371 km"),
    "mars": dict(layers=[("Crust", 0, "", (.50, .20, .09), 0, .5), ("Mantle", 37, "~37 km", (.60, .17, .05), .12, .5), ("Liquid core", 1560, "~1,560 km", MELT, .50, .5)],
                 stops=[("Valles Marineris", 9.3, "~9.3 km")], end="3,390 km"),
    "moon": dict(layers=[("Crust", 0, "", (.40, .39, .38), 0, .5), ("Mantle", 40, "~40 km", (.34, .25, .19), .03, .5), ("Soft hot rock", 1257, "~1,257 km", (.70, .20, .05), .35, .5),
                         ("Liquid outer core", 1407, "~1,407 km", MELT, .50, .5), ("Solid inner core", 1497, "~1,497 km", IRON, .75, .3)], stops=[], end="1,737 km"),
    "mercury": dict(layers=[("Rock shell", 0, "", (.36, .31, .27), 0, .5), ("Giant iron core", 420, "~420 km", MELT, .50, .5)], stops=[], end="2,440 km"),
    "sun": dict(layers=[("Convection zone", 0, "", (1., .30, .04), 1.1, .9), ("Radiative zone", 209000, "~209,000 km", (1., .55, .13), 1.6, .35), ("Core", 522000, "~522,000 km", (1., .88, .62), 2.6, .2)],
                stops=[], end="695,700 km"),
}


def smooth(ts, vs, t):
    """value at time t: rests at every key, soft between them"""
    i = int(np.clip(np.searchsorted(ts, t, side="right") - 1, 0, len(ts) - 2))
    return vs[i] + (vs[i + 1] - vs[i]) * float(ease((t - ts[i]) / max(1e-6, ts[i + 1] - ts[i])))


class Deep(Scene):
    """one dive without a cut: from space through every layer to the center, then back out to see all"""

    def __init__(self, keys, look, title, rng, leg=9.5):
        k = self.key = keys[0]
        q = self.q = INSIDE[k]
        self.rad = D.A[k]["km"] / 2
        st = [(n, d, t, False) for n, d, t in q["stops"]] + [(x[0], x[1], x[2], True) for x in q["layers"][1:]]
        self.stops = sorted(st, key=lambda v: v[1]) + [("Center", self.rad, q["end"], True)]
        self.leg, self.t0 = leg, 5.0
        super().__init__([k], look, title, self.t0 + leg * len(self.stops) + 7.5)
        self.spin = rng.uniform(0, 360)
        for i in range(len(self.stops)):
            self.say((self.t0 + i * leg + 1.6) * FPS, "voice", k)
        self.learn = ""
        T, Z, P = [0.0, 2.2], [3.1, 2.9], [0.0, 0.0]         # times, log-ish distance, depth of the point we look at
        for i, (n, d, s, big) in enumerate(self.stops):
            lo = self.stops[i + 1][1] if i + 1 < len(self.stops) else self.rad
            x = d / self.rad
            w = float(np.clip(max(x * 2.6, .0045), .0045, .95)) if i + 1 < len(self.stops) else .62
            for a in (1.9, leg):                             # arrive, then drift slowly on
                T.append(self.t0 + i * leg + a)
                Z.append(w * (1.0 if a < 2 else .90))
                P.append(min(1.0, x + (0 if a < 2 else min(.02, (lo - d) / self.rad * .1))))
        e = self.frames / FPS
        T += [e - 3.6, e]
        Z += [2.7, 2.6]
        P += [1.0, 1.0]
        self.T, self.Z, self.P = T, [math.log(z) for z in Z], P

    def at(self, f):
        t = f / FPS
        return math.exp(smooth(self.T, self.Z, t)), smooth(self.T, self.P, t)

    def frame(self, f):
        z, p = self.at(f)
        now = self.stops[int(np.clip((f / FPS - self.t0) // self.leg, 0, len(self.stops) - 1))][0]
        out = float(ease((z - .9) / 1.6))                    # 1 = far outside, 0 = at the cut wall
        an = math.radians(38)                                # the line on the wall along which we go down
        q = 1 - p
        m = (q * math.cos(an), 0.0, q * math.sin(an))
        m = tuple(c * (1 - out) for c in m)
        d = np.array([.55 * out + .10, -1.0, .30 * out + .10])
        d = d / np.linalg.norm(d) * z * 1.25
        b = body(self.key, (0, 0, 0), 1.0, self.spin + f * .02, 0)
        b[0][4] = R.CUT
        L = [((1 - x[1] / self.rad), x[3], x[4], x[5]) for x in self.q["layers"]]
        B = [b]
        for n, dp, s, big in self.stops:                     # a bright point where a place is
            if not big:
                r = 1 - dp / self.rad
                B.append(R.ball((r * math.cos(an), -.0002, r * math.sin(an)), .00010, None, R.GLOW, color=(1, .9, .6), power=2.4 if n == now else .25))
        return dict(balls=B, cam=dict(pos=tuple(np.array(m) + d), look=m, fov=46), env=self.env(f, floor=0, light=(.35, -.8, .5), sky=.45, stars=.8, layers=L))

    def marks(self):
        """[(second, name, number)] for the description"""
        return [(self.t0 + i * self.leg, s[0], s[2]) for i, s in enumerate(self.stops)]

    def hud(self, f):
        t = f / FPS - self.t0
        i = int(t // self.leg)
        if t < 0 or i >= len(self.stops):
            return []
        u = t - i * self.leg
        n, d, s, _ = self.stops[i]
        return [("name", n, s, float(np.clip((u - 1.3) * 2, 0, 1) * np.clip((self.leg - .1 - u) * 3, 0, 1)))]


def facts(k):
    """everything we know for sure about one world: [(name, number)]"""
    q, o = D.A[k], [("Size", D.big(D.A[k]))]
    if k in D.FAR:
        o.append(("From the Sun" if q.get("au") else "From its planet", D.far(k)))
    if q.get("day"):
        h = abs(q["day"])
        o.append(("One turn", f"{h:.1f} hours" if h < 72 else f"{h / 24:.1f} days"))
    if q.get("year"):
        o.append(("One year", f"{q['year']:,.0f} days" if q["year"] < 800 else f"{q['year'] / 365.25:.1f} Earth years"))
    if q.get("v"):
        o.append(("Speed", f"{q['v'] * 3600:,.0f} km/h"))
    if q.get("g") and k != "sun":
        o.append(("Gravity", f"{q['g']:g} m/s²"))
    if q.get("t") is not None:
        o.append(("Temperature", f"{q['t']:,}°C".replace("-", "−")))
    if q.get("esc"):
        o.append(("Escape speed", f"{q['esc'] * 3600:,.0f} km/h"))
    if q.get("moons"):
        o.append(("Moons" if q["moons"] > 1 else "Moon", f"{q['moons']}"))
    return o


class Close(Scene):
    """one slow flight around one world while its numbers appear"""

    def __init__(self, keys, look, title, rng, leg=11.0, only=None):
        k = self.key = keys[0]
        self.facts, self.leg = [q for q in facts(k) if not only or q[0] in only], leg
        super().__init__([k], look, title, 3.0 + leg * len(self.facts) + 3.0)
        s = self.side = rng.choice((-1, 1))
        n = len(self.facts)
        e = self.frames / FPS
        self.T = [0.0] + [3.0 + leg * (i + .55) for i in range(n)] + [e]
        W = reach(k)
        big = [3.3, 2.3, 1.75, 2.9, 2.0, 3.4, 1.7, 2.6, 2.1]
        o = rng.randrange(len(big))
        self.Z = [4.6 * W ** .8] + [max(1.62, big[(i + o) % len(big)]) * W ** .7 for i in range(n)] + [4.2 * W ** .8]
        self.X = [0.0] + [s * (-1) ** i * (.50 if self.Z[i + 1] < 2.5 else .30) for i in range(n)] + [0.0]
        self.H = [10.0] + [rng.uniform(-16, 26) for _ in range(n)] + [12.0]
        self.spin = rng.uniform(0, 360)
        for i in range(n):
            self.say((3.0 + i * leg + .5) * FPS, "voice", k)

    def frame(self, f):
        t = f / FPS
        z, x, h = smooth(self.T, self.Z, t), smooth(self.T, self.X, t), math.radians(smooth(self.T, self.H, t))
        a = math.radians(self.side * (-38 + 112 * t / (self.frames / FPS)))
        d = np.array([math.sin(a) * math.cos(h), -math.cos(a) * math.cos(h), math.sin(h)])
        right = np.array([math.cos(a), math.sin(a), 0.0])
        q = D.A[self.key]
        b = body(self.key, (0, 0, 0), 1.0, self.spin + t * (5 if q.get("day", 1) >= 0 else -5), min(28, q.get("tilt", 0)) if q.get("tilt", 0) <= 90 else None)
        return dict(balls=[b], cam=dict(pos=tuple(d * z), look=tuple(right * x), fov=44), env=self.env(f, floor=0, light=(self.side * .55, -.72, .35), sky=.7, stars=.9))

    def marks(self):
        return [(3.0 + i * self.leg,) + q for i, q in enumerate(self.facts)]

    def hud(self, f):
        t = f / FPS - 3.0
        i = int(t // self.leg)
        if t < 0 or i >= len(self.facts):
            return []
        u = t - i * self.leg
        return [("name",) + self.facts[i] + (float(np.clip((u - .3) * 2, 0, 1) * np.clip((self.leg - .1 - u) * 3, 0, 1)),)]


# ground and air: colour of the ground, hills, big craters, cracks, colour of the sky low and high (black = no air), stars
LAND = {
    "mercury": ((.30, .26, .23), .05, .50, 0, None, None), "venus": ((.42, .20, .06), .05, .02, 0, (.62, .33, .09), (.42, .20, .05)),
    "earth": ((.36, .27, .15), .08, 0, 0, (.50, .64, .82), (.09, .22, .55)),
    "moon": ((.34, .34, .35), .07, .45, 0, None, None), "mars": ((.42, .17, .07), .08, .25, 0, (.50, .30, .17), (.16, .10, .07)),
    "io": ((.55, .45, .16), .11, .03, 0, None, None), "europa": ((.55, .55, .56), .03, .03, 1, None, None), "ganymede": ((.34, .31, .28), .05, .30, .25, None, None),
    "callisto": ((.19, .16, .13), .04, .55, 0, None, None), "titan": ((.30, .15, .05), .05, .01, 0, (.42, .22, .05), (.26, .12, .03)),
    "enceladus": ((.66, .69, .72), .04, .12, .30, None, None), "mimas": ((.42, .42, .43), .07, .55, 0, None, None), "tethys": ((.55, .55, .55), .06, .45, 0, None, None),
    "dione": ((.48, .48, .48), .07, .40, 0, None, None), "rhea": ((.44, .44, .43), .05, .50, 0, None, None), "iapetus": ((.20, .15, .11), .11, .45, 0, None, None),
    "triton": ((.52, .44, .41), .04, .06, .15, None, None), "pluto": ((.48, .36, .28), .09, .15, 0, None, None), "charon": ((.30, .29, .29), .08, .35, 0, None, None),
    "ceres": ((.20, .19, .18), .06, .50, 0, None, None), "vesta": ((.32, .30, .28), .09, .50, 0, None, None),
}
HOME = dict(io="jupiter", europa="jupiter", ganymede="jupiter", callisto="jupiter", mimas="saturn", enceladus="saturn", tethys="saturn", dione="saturn", rhea="saturn", titan="saturn", iapetus="saturn",
            triton="neptune", charon="pluto", moon="earth")
DIST = {k: D.A[k]["dist"] * 1e3 for k in HOME}               # km from the center of the planet
CLOUDY = ("venus", "titan")                                  # nothing can be seen through these clouds


def sky(k):
    """what stands in the sky of world k: [(key, distance in km, half size in degrees)], the biggest first. Distances are the mean of the orbits, moons at their nearest"""
    o = []
    p = HOME.get(k)
    if k in CLOUDY:
        return o
    if p:
        o.append((p, DIST[k]))
        for m in HOME:
            if HOME[m] == p and m != k:
                o.append((m, abs(DIST[m] - DIST[k])))
    o += [(m, DIST[m]) for m in HOME if HOME[m] == k]
    s = D.FAR[p or k]
    o.append(("sun", s))
    return sorted([(m, d, math.degrees(math.asin(min(.9, D.A[m]["km"] / 2 / d)))) for m, d in o], key=lambda v: -v[2])


def ridge(az, seed, hills, craters):
    """how high (degrees) the land stands in this direction"""
    E = np.zeros(130)
    E[36], E[37], E[39] = hills, craters, seed
    x, y = math.sin(math.radians(az)), math.cos(math.radians(az))
    return max(math.degrees(math.atan2(R._rise(x * t, y * t, E) - 3.4, t)) for t in np.geomspace(12, 1400, 90))


class Stand(Scene):
    """we stand on one world and look around: its real sky, every size as the eye would see it. only = which things we look at"""

    def __init__(self, keys, look, title, rng, leg=8.0, only=None, head=4.0, tail=3.0):
        k = self.key = keys[0]
        self.sky = [s for s in sky(k) if s[2] > .035 or s[0] == "sun"]
        if only:
            self.sky = [s for s in self.sky if s[0] in only]
        self.sky = [s for s in self.sky if s[0] != "sun"][:7] + [s for s in self.sky if s[0] == "sun"]
        self.leg, self.head = leg, head
        self.side, self.seed = rng.choice((-1, 1)), rng.uniform(1, 60)
        self.spin, g = rng.uniform(0, 360), LAND[k]
        az, a, t, self.go = [], 0.0, head, []
        for i, s in enumerate(self.sky):
            b = self.sky[i - 1] if i else s
            a += 0 if i == 0 else b[2] * 1.3 + s[2] * 1.3 + 22
            sun = s[0] == "sun" and i
            if sun:
                a = max(a + 35, 150.0)                       # the Sun stands far from the moons: so we see their bright side
            far = (a - az[-1] * self.side) / 24 if i else 2.6
            far = float(np.clip(far, 2.6, 6.5))
            az.append(a * self.side)
            self.go.append((t, far, far + leg - 2.6))        # start, time of the turn, end
            t += far + leg - 2.6
        super().__init__([k] + [s[0] for s in self.sky], look, title, t + tail)
        self.az = az
        self.fov = [float(np.clip(s[2] * 5.0, 11 if s[2] > .25 else 7, 56)) for s in self.sky]
        self.h = [max(ridge(z + d * s[2], self.seed, g[1], g[2]) for d in (-1, -.5, 0, .5, 1)) + s[2] * (1.12 if s[2] > 3 else 1.5) + v * (.10 if s[2] > 3 else .14) for z, s, v in zip(az, self.sky, self.fov)]
        self.T, self.A, self.F, self.U = [0.0], [az[0] - 16.0 * self.side], [58.0], [13.0]
        for i, (t, far, n) in enumerate(self.go):
            for a in (0, 1):
                self.T.append(t + (far if a == 0 else n - .4))
                self.A.append(az[i] + self.side * a * self.fov[i] * .05)
                self.F.append(self.fov[i] * (1 - .07 * a))
                self.U.append(self.h[i] - self.fov[i] * .06)
            self.say((t + far * .8) * FPS, "voice", self.sky[i][0])
        self.T.append(self.frames / FPS + .1)
        self.A.append(az[-1] - 6 * self.side if tail > 1 else self.A[-1])
        self.F.append(56.0 if tail > 1 else self.F[-1])
        self.U.append(13.0 if tail > 1 else self.U[-1])

    def frame(self, f):
        t, g = f / FPS, LAND[self.key]
        a, u, fov = (smooth(self.T, v, t) for v in (self.A, self.U, self.F))
        B, d = [], 4000.0
        l = (.5 * self.side, -.6, .45)
        for i, (m, km, r) in enumerate(self.sky):
            x, y = math.radians(self.az[i]), math.radians(self.h[i] + .004 * t)
            p, s = (d * math.cos(y) * math.sin(x), d * math.cos(y) * math.cos(x), d * math.sin(y)), d * math.tan(math.radians(r))
            b = body(m, p, s, self.spin + t * .5)
            if m == "saturn":                                # its moons fly in the plane of the rings: from there the rings are a thin line. Only Iapetus looks at them from the side
                e = R.turn(18, self.spin + t * .5, math.degrees(y) + (14.5 if self.key == "iapetus" else .35))
                q = math.radians(-self.az[i])                # the same view in every direction we look
                b[0][6:15] = (np.array([[math.cos(q), -math.sin(q), 0], [math.sin(q), math.cos(q), 0], [0, 0, 1]]) @ e).reshape(-1)
            if m == "sun":
                b[0][18], b[0][15:18], b[0][19:22], b[0][22] = 4.0, (1, .95, .86), (1, .9, .74), .5
                b = (b[0], None)
                B.append(R.ball(tuple(c * .999 for c in p), max(s * 1.5, d * math.tan(math.radians(.0045 * fov))), None, R.GLOW, color=(1, .93, .82), power=1.0))
                l = (math.sin(x), math.cos(x), max(.22, math.sin(y) * 2)) if len(self.sky) > 1 else (math.sin(x) * .9 - .7 * self.side * math.cos(x), math.cos(x) * .9 + .7 * self.side * math.sin(x), .42)
            B.append(b)
        e = dict(ground=1, mirror=0, floorcol=g[0], hills=g[1], craters=g[2], cracks=g[3], air=g[4] or (0, 0, 0), zenith=g[5] or (0, 0, 0), seed=self.seed, fade=320.0, ambient=.02,
                 light=l, sky=0 if g[4] else .6 * float(np.clip((fov - 14) / 36, 0, 1)), stars=0 if g[4] else .8, sun=1.5)
        x, y = math.radians(a), math.radians(u)
        return dict(balls=B, cam=dict(pos=(0, 0, 3.4), look=(40 * math.sin(x) * math.cos(y), 40 * math.cos(x) * math.cos(y), 3.4 + 40 * math.sin(y)), fov=fov), env=self.env(f, **e))

    def hud(self, f):
        t = f / FPS
        o = [("note", "Standing on " + ("the " if self.key == "moon" else "") + D.A[self.key]["name"])] if t > 2.4 or self.head < 2 else []
        for (a, far, n), m in zip(self.go, self.sky):
            if a <= t < a + n:
                u = t - a
                o.append(("name", D.A[m[0]]["name"], D.number_km(m[1]), float(np.clip((u - far * .75) * 2, 0, 1) * np.clip((n - .2 - u) * 3, 0, 1))))
        return o


class Chain(Scene):
    """several places one after the other, with a soft change between them"""

    def link(self, sub, look, title, leg):
        self.leg, self.sub, self.at0, t, keys = leg, sub, [], 0, []
        for s in sub:
            self.at0.append(t)
            t += s.frames
            keys += s.keys
        Scene.__init__(self, list(dict.fromkeys(keys)), look, title, t / FPS)
        for a, s in zip(self.at0, sub):
            self.events += [(e[0] + a / FPS,) + e[1:] for e in s.events]

    def get(self, f):
        i = int(np.searchsorted(self.at0, f, side="right") - 1)
        return self.sub[i], f - self.at0[i], i

    def dark(self, f):
        s, g, i = self.get(f)
        return min(1.0, (g + 1) / 14 if i else 1.0, (s.frames - g) / 14 if i < len(self.sub) - 1 else 1.0)

    def frame(self, f):
        s, g, _ = self.get(f)
        return s.frame(g)

    def hud(self, f):
        s, g, i = self.get(f)
        o = s.hud(g)
        if len(self.sub) > 1 and not isinstance(s, Stand) and (i or g > 2.4 * FPS):
            o = [("note", D.A[s.key]["name"])] + o
        return o

    def marks(self):
        o = []
        for a, s in zip(self.at0, self.sub):
            w = ("the " if s.key in ("moon", "sun") else "") + D.A[s.key]["name"]
            if isinstance(s, Stand):
                o += [(a / FPS + t, D.A[m[0]]["name"] + " from " + w, D.number_km(m[1])) for (t, _, _), m in zip(s.go, s.sky)]
            else:
                o += [(a / FPS + t, (D.A[s.key]["name"] + ": " if len(self.sub) > 1 else "") + b, c) for t, b, c in s.marks()]
        return o


class Dive(Chain):
    """down into one world after the other"""

    def __init__(self, keys, look, title, rng, leg=8.0):
        self.link([Deep([k], look, title, rng, leg) for k in keys], look, title, leg)


class Tour(Chain):
    """the look at the sky from one world after the other. keys = the worlds; '>jupiter' = only look at Jupiter. One world alone: first we fly to it, then we land"""

    def __init__(self, keys, look, title, rng, leg=8.0):
        only = [k[1:] for k in keys if k[0] == ">"] or None
        keys = [k for k in keys if k[0] != ">" and k not in CLOUDY]
        sub = [] if len(keys) > 1 else [Close(keys, look, title, rng, leg, ("Size", "From its planet", "One turn", "Speed", "Gravity"))]
        for i, k in enumerate(keys):
            sub.append(Stand([k], look, title, rng, leg, only, .9 if sub else 4.0, 3.0 if i == len(keys) - 1 else .6))
        self.link(sub, look, title, leg)


def ideas():
    """-> [(family, key, title, hook, keys, (kind, keys, None), heroes)]"""
    o, A = [], D.A
    nm = lambda k: ("the " if k in ("moon", "sun") else "") + A[k]["name"]                                     # noqa: E731
    for k in [k for k, q in A.items() if q["kind"] not in ("star", "hole", "exo", "thing")]:
        if len(facts(k)) >= 6:
            o.append(("close", k, f"One Flight Around {nm(k)}: The Real Numbers", "", [k], ("close", [k], None), [k]))
    for L, t in ((["earth"], "Journey to the Center of the Earth: Every Layer in km"), (["sun", "earth", "moon", "mars", "mercury"], "Inside 5 Worlds: Every Layer Down to the Center in km"),
                 (["moon", "mercury", "mars"], "Journey to the Center of the Moon, Mercury and Mars: Every Layer in km"), (["sun", "mars", "moon"], "Journey to the Center of the Sun, Mars and the Moon: Every Layer in km")):
        o.append(("deep", "|".join(L), t, "", L, ("deep", L, None), L))
    for k in LAND:
        if k not in CLOUDY and k in HOME and len([x for x in sky(k) if x[2] > .035]) >= 4:
            o.append(("stand", k, f"Standing on {nm(k)}: The Real Sky and Distances in km", "", [k], ("stand", [k], None), [HOME[k], k]))
    sun = lambda *k: [">sun"] + list(k)                                                                        # noqa: E731
    for key, t, L in (("sun|all", "The Sun Seen From 12 Other Worlds: The Real Size in the Sky", sun("mercury", "earth", "mars", "vesta", "ceres", "io", "europa", "callisto", "enceladus", "iapetus", "triton", "pluto")),
                      ("sun|ice", "The Sun Seen From 8 Worlds of Ice: The Real Size in the Sky", sun("europa", "ganymede", "enceladus", "tethys", "rhea", "triton", "pluto", "charon")),
                      ("sun|rock", "The Sun Seen From 8 Worlds of Rock: The Real Size in the Sky", sun("mercury", "earth", "moon", "mars", "vesta", "ceres", "io", "callisto")),
                      ("jupiter", "Jupiter and the Sun Seen From 4 Moons: The Real Size in the Sky", [">jupiter", ">sun", "callisto", "ganymede", "europa", "io"]),
                      ("saturn", "Saturn and the Sun Seen From 6 Moons: The Real Size in the Sky", [">saturn", ">sun", "iapetus", "rhea", "dione", "tethys", "enceladus", "mimas"]),
                      ("home", "10 Moons and the Planet in Their Sky: The Real Size", [">earth", ">jupiter", ">saturn", ">neptune", ">pluto", "iapetus", "moon", "callisto", "ganymede", "triton", "europa", "charon", "io", "enceladus", "mimas"])):
        W, see_ = [k for k in L if k[0] != ">"], [k[1:] for k in L if k[0] == ">"]
        o.append(("stand", key, t, "", W, ("stand", L, None), see_[:2] + W[-2:]))
    return o
