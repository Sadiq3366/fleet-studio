"""The scenes of the "lab" style: STATIONS (what stands on the stand) x ACTS (what meets it and which setting rises).

One idea = station | thing | setting. A new colour, stone or shape is never counted as a new idea.
Every idea runs through the same physics; lab_ideas.py plays each one and keeps it only if the setting changes the ending."""
import hashlib
import math

import numpy as np

import lab_shapes as S
from lab_sim import World, prim

STATIONS = {}


def station(name, words, knob=None, levels=None, label=None, top=1.75, reach=.22, T=3.6):
    """words = how titles name it. knob = the station's own setting (levels, label). top = height things fall from.
    reach = how wide the pile of things may be"""
    def deco(fn):
        STATIONS[name] = dict(fn=fn, words=words, knob=knob, levels=levels, label=label, top=top, reach=reach, T=T)
        return fn
    return deco


RPM = [0, 30, 90, 240]
P = prim


def spin(pos, axis, rpm, tilt=(0, 0, 0)):
    def f(t):
        a = [tilt[0], tilt[1], tilt[2]]
        a[axis] += rpm * 6 * t
        return pos, tuple(a)
    return f


def roll_y(pos, rpm):
    """a cylinder lying along y (turned by 90 degrees about x) that rolls about its own axis"""
    return lambda t: (pos, (0, rpm * 6 * t, 0))


def log(r, hh, pos, mat="marble", mu=.5, rpm=0, axis="y"):
    """lying cylinder = six-sided-free: drawn and solved as a capsule/cylinder with its z turned to the side"""
    base = (90, 0, 0) if axis == "y" else (0, 90, 0)
    if not rpm:
        return P("cyl", (r, hh, .015), pos, base, mat, mu)
    return P("cyl", (r, hh, .015), pos, base, mat, mu, move=_lie(pos, rpm, axis))


class _lie:
    def __init__(self, pos, rpm, axis):
        self.pos, self.rpm, self.axis = pos, rpm, axis

    def __call__(self, t):                                   # euler order is x, y, z: turning about its own z = first
        return self.pos, ("spin", self.axis, self.rpm * 6 * t)


@station("funnel", "a Glass Funnel", "gap", [.12, .17, .22, .30], "Hole {cm} cm")
def _(k):
    return [P("funnel", (k or .2, .62, .32, .02), (0, 0, 1.0), mat="glass", mu=.12)]


@station("hoop", "a Steel Ring", "gap", [.24, .30, .36, .46], "Ring {cm} cm")
def _(k):
    return [P("ring", ((k or .36) + .05, .05), (0, 0, .95), mat="chrome")]


@station("disc", "a Spinning Disc", "rpm", RPM, "{k} RPM", top=1.3, T=4.2)
def _(k):
    n = 90 if k is None else k
    return [P("cyl", (.62, .05, .02), (0, 0, .30), mat="marble", mu=.5, move=spin((0, 0, .3), 2, n)),
            P("cyl", (.10, .13, .01), (0, 0, .13), mat="chrome")]


@station("grid", "Steel Bars", "gap", [.10, .16, .22, .30], "Gap {cm} cm")
def _(k):
    g = (k or .17) + .07
    return [P("capsule", (.035, .55), (g * i, 0, .8), (90, 0, 0), "chrome", .2) for i in np.arange(-3, 4) if abs(g * i) < .8]


@station("cross", "a Wire Net", "gap", [.12, .18, .24, .32], "Net {cm} cm")
def _(k):
    g = (k or .2) + .05
    I = [i for i in np.arange(-3.5, 4.5) if abs(g * i) < .62]
    return [P("capsule", (.022, .6), (g * i, 0, .85), (90, 0, 0), "chrome", .2) for i in I] + \
           [P("capsule", (.022, .6), (0, g * i, .85), (0, 90, 0), "chrome", .2) for i in I]


@station("ramp", "a Marble Ramp", "deg", [5, 15, 30, 50], "Angle {k}°", top=1.55, T=3.6)
def _(k):
    a = 24 if k is None else k
    return [P("box", (.62, .34, .05, .02), (0, 0, .62), (0, a, 0), "marble", .3)]


@station("zigzag", "Zigzag Ramps", "deg", [8, 16, 26, 38], "Angle {k}°", top=2.1, T=4.6)
def _(k):
    a = 24 if k is None else k
    return [P("box", (.42, .3, .035, .015), (s * .22, 0, z), (0, -s * a, 0), "marble", .25) for s, z in ((-1, 1.45), (1, .95), (-1, .45))]


@station("pegs", "a Peg Tower", "gap", [.16, .22, .28, .36], "Gap {cm} cm", top=2.1, T=4.4)
def _(k):
    g = (k or .26) + .12
    return [P("cyl", (.06, .3, .015), (g * (i + .5 * (r % 2)), 0, .45 + .33 * r), (90, 0, 0), "marble", .2)
            for r in range(4) for i in range(-3, 4) if abs(g * (i + .5 * (r % 2))) < .72]


@station("rollers", "Two Rollers", "rpm", [0, 20, 60, 160], "{k} RPM", T=4.2)
def _(k):
    n = 40 if k is None else k
    return [log(.24, .42, (s * .33, 0, .8), rpm=s * n, mu=.8) for s in (-1, 1)]


@station("paddle", "a Paddle Wheel", "rpm", [0, 20, 60, 160], "{k} RPM", T=4.2)
def _(k):
    n = 45 if k is None else k
    return [P("box", (.55, .3, .03, .015), (0, 0, .85), (0, a, 0), "marble", .4, move=spin((0, 0, .85), 1, n, (0, a, 0))) for a in (0, 60, 120)]


@station("beater", "a Giant Mixer", "rpm", RPM, "{k} RPM", top=1.6, T=4.2)
def _(k):
    n = 70 if k is None else k
    a = lambda i: math.radians(i * 90)                       # noqa: E731
    return [P("cyl", (.62, .04, .015), (0, 0, .12), mat="marble", mu=.3),
            P("funnel", (.60, .60, .20, .015), (0, 0, .36), mat="glass", mu=.1)] + \
           [P("capsule", (.035, .22), (0, 0, 0), mat="chrome", mu=.3, move=_orbit(.38 if i % 2 else .2, a(i), n, .42)) for i in range(4)]


class _orbit:
    def __init__(self, r, a, rpm, z, rot=(0, 0, 0)):
        self.r, self.a, self.w, self.z = r, a, rpm * 2 * math.pi / 60, z

    def __call__(self, t):
        q = self.a + self.w * t
        return (self.r * math.cos(q), self.r * math.sin(q), self.z), (0, 0, math.degrees(q))


@station("hammer", "a Swinging Hammer", "speed", [2, 4, 7, 11], "{k} m/s", top=1.25, reach=.18, T=3.6)
def _(k):
    v = 6 if k is None else k
    f = v / (1.45 * math.radians(75))

    def rod(t, d):
        a = 75 * math.cos(f * max(0, t - .7)) if t > .7 else 75
        r = math.radians(a)
        return (-math.sin(r) * d, 0, 2.2 - math.cos(r) * d), (0, a, 0)
    return [P("cyl", (.22, .30, .02), (0, 0, .30), mat="marble", mu=.5),
            P("box", (.13, .2, .13, .02), (0, 0, 0), mat="steel", move=lambda t: rod(t, 1.45)),
            P("cyl", (.02, .68, .005), (0, 0, 0), mat="chrome", move=lambda t: rod(t, .68))]


@station("press", "a Steel Press", "speed", [.2, .5, 1, 2], "{k} m/s", top=.62, T=4.0)
def _(k):
    v = .6 if k is None else k

    def z(t):
        d = max(0.0, t - .8) * v
        return max(.17, 1.75 - d) if d < 2.6 else min(1.75, .17 + (d - 2.6))
    return [P("cyl", (.5, .05, .015), (0, 0, .05), mat="marble", mu=.4),
            P("cyl", (.46, .07, .02), (0, 0, 1.75), mat="steel", mu=.4, move=lambda t: ((0, 0, z(t)), (0, 0, 0))),
            P("cyl", (.07, .8, .005), (0, 0, 2.5), mat="chrome", move=lambda t: ((0, 0, z(t) + .85), (0, 0, 0)))]


@station("spikes", "a Bed of Cones", "gap", [.10, .18, .26, .36], "Gap {cm} cm", top=1.6)
def _(k):
    g = (k or .2) + .14
    I = [i for i in range(-3, 4) if abs(g * i) < .6]
    return [P("cone", (.07, .012, .2), (g * i, g * j, .2), mat="marble", mu=.3) for i in I for j in I if len(I) < 6 or (i + j) % 2 == 0]


@station("cone", "a Stone Cone", "size", [.04, .10, .18, .28], "Tip {cm} cm", top=1.75)
def _(k):
    return [P("cone", (.42, k or .07, .45), (0, 0, .45), mat="marble", mu=.3)]


@station("globe", "a Marble Globe", "size", [.15, .25, .38, .52], "Globe {cm} cm")
def _(k):
    r = k or .34
    return [P("sphere", (r,), (0, 0, .75), mat="marble", mu=.35), P("cyl", (.05, .3, .01), (0, 0, .28), mat="chrome")]


@station("launcher", "a Launch Pad", "speed", [2, 4, 6, 8], "{k} m/s", top=.75, T=4.2)
def _(k):
    v = 4.5 if k is None else k

    def z(t):
        q = (t - .9) * v
        return .1 + .38 * (0 if q < 0 else min(1.0, q / .38) if t < 1.6 else max(0.0, 1 - (t - 1.6)))
    return [P("cyl", (.45, .06, .02), (0, 0, .1), mat="marble", mu=.5, move=lambda t: ((0, 0, z(t)), (0, 0, 0))),
            P("cyl", (.08, .3, .01), (0, 0, -.2), mat="chrome", move=lambda t: ((0, 0, z(t) - .34), (0, 0, 0)))]


@station("belt", "Rolling Pins", "rpm", [10, 40, 100, 240], "{k} RPM", top=1.4, T=3.8)
def _(k):
    n = 60 if k is None else k
    return [log(.085, .36, (-.6 + .2 * i, 0, .5), rpm=n, mu=.7) for i in range(7)]


@station("bowl", "a Stone Bowl", "size", [.3, .42, .54, .68], "Bowl {cm} cm", top=1.7)
def _(k):
    r = k or .5
    return [P("funnel", (.16, r, .16, .03), (0, 0, .28), mat="black", mu=.2), P("cyl", (.18, .035, .01), (0, 0, .11), mat="black", mu=.2)]


@station("hole", "a Hole in the Floor", "gap", [.14, .20, .27, .36], "Hole {cm} cm", top=1.7)
def _(k):
    return [P("holed", (.62, .62, .06, .02, k or .25), (0, 0, .75), (0, 0, 45), "marble", .3)] + \
           [P("cyl", (.035, .36, .01), (.62 * math.cos(a), .62 * math.sin(a), .34), mat="chrome") for a in np.radians([0, 90, 180, 270])]


@station("tube", "a Glass Tube", "gap", [.17, .23, .29, .38], "Tube {cm} cm", top=2.05)
def _(k):
    r = k or .27
    return [P("funnel", (r + .02, r + .02, .5, .02), (0, 0, .92), mat="glass", mu=.1), P("funnel", (r + .02, r + .24, .1, .02), (0, 0, 1.52), mat="glass", mu=.1)]


@station("sweeper", "a Spinning Bar", "rpm", [10, 40, 100, 240], "{k} RPM", top=1.2, T=4.0)
def _(k):
    n = 60 if k is None else k
    return [P("cyl", (.62, .1, .02), (0, 0, .1), mat="marble", mu=.3),
            P("capsule", (.045, .52), (0, 0, .3), (0, 90, 0), "chrome", .3, move=lambda t: ((0, 0, .3), (0, 90, n * 6 * t))),
            P("cyl", (.05, .12, .01), (0, 0, .3), mat="chrome")]


@station("shaker", "a Shaking Table", "speed", [0, 2, 5, 9], "{k} Hz", top=1.0, T=4.2)
def _(k):
    n = 4 if k is None else k
    m = lambda t: ((.07 * math.sin(2 * math.pi * n * t), 0, .35), (0, 0, 0))                                         # noqa: E731
    return [P("cyl", (.5, .05, .02), (0, 0, .35), mat="marble", mu=.45, move=m), P("cyl", (.12, .14, .02), (0, 0, .14), mat="steel")]


@station("steps", "Marble Steps", "size", [.06, .12, .18, .26], "Step {cm} cm", top=2.0, T=4.4)
def _(k):
    h = k or .16
    return [P("box", (.13, .34, .03 + h * (5 - i) / 2, .01), (-.62 + .26 * i, 0, .03 + h * (5 - i) / 2), mat="marble", mu=.3) for i in range(6)]


@station("gates", "Three Rings", "gap", [.24, .30, .36, .46], "Rings {cm} cm", top=2.15, T=4.0)
def _(k):
    r = (k or .37) + .04
    return [P("ring", (r, .04), (x, 0, z), mat=m, mu=.2) for x, z, m in ((0, 1.5, "chrome"), (.12, 1.0, "gold"), (0, .5, "chrome"))]


@station("rocker", "a Rocking Tray", "deg", [5, 12, 22, 35], "Tilt {k}°", top=1.3, T=4.8)
def _(k):
    a = 18 if k is None else k
    m = lambda dx, dz: (lambda t: _tray(a * math.sin(2.4 * t), dx, dz))                                              # noqa: E731
    return [P("box", (.55, .32, .035, .015), (0, 0, .5), mat="marble", mu=.2, move=m(0, 0)),
            P("box", (.03, .32, .07, .01), (0, 0, .5), mat="marble", mu=.2, move=m(-.55, .07)),
            P("box", (.03, .32, .07, .01), (0, 0, .5), mat="marble", mu=.2, move=m(.55, .07)), log(.12, .3, (0, 0, .34), "steel")]


def _tray(a, dx, dz):
    r = math.radians(a)
    return (dx * math.cos(r) + dz * math.sin(r), 0, .5 - dx * math.sin(r) + dz * math.cos(r)), (0, a, 0)


@station("clapper", "Clapping Walls", "speed", [1, 2, 4, 7], "{k} Claps/s", top=1.2, T=4.0)
def _(k):
    n = 2 if k is None else k
    x = lambda t: .16 + .30 * (.5 + .5 * math.cos(2 * math.pi * n * t))                                               # noqa: E731
    return [P("box", (.05, .34, .3, .02), (s, 0, .36), mat="marble", mu=.3, move=(lambda s: lambda t: ((s * (x(t) + .05), 0, .36), (0, 0, 0)))(s)) for s in (-1, 1)]


@station("spiral", "a Spiral Slide", "deg", [6, 14, 24, 36], "Slope {k}°", top=2.0, reach=.12, T=5.0)
def _(k):
    a = 20 if k is None else k
    n, out = 22, [P("cyl", (.05, .85, .01), (0, 0, .85), mat="chrome")]
    for i in range(n):
        q = math.radians(-90 + i * 24)
        z = 1.55 - i * .155 * math.tan(math.radians(a))
        if z > .06:
            out.append(P("box", (.2, .1, .02, .008), (.25 * math.cos(q), .25 * math.sin(q), z), (-a, 0, math.degrees(q)), "marble", .12))
    return out


@station("drum", "a Turning Drum", "rpm", [0, 15, 45, 110], "{k} RPM", top=.95, reach=.2, T=4.8)
def _(k):
    n = 30 if k is None else k

    def wall(b):
        def m(t):
            q = b + n * 6 * t
            r = math.radians(q)
            return (.55 * math.sin(r), 0, .85 + .55 * math.cos(r)), (0, q, 0)
        return m
    return [P("box", (.16, .3, .02, .008), (0, 0, 0), mat="marble", mu=.5, move=wall(30 * i)) for i in range(12)] + \
           [P("box", (.03, .28, .05, .008), (0, 0, 0), mat="steel", mu=.5, move=_fin(120 * i, n)) for i in range(3)] + \
           [P("none" if False else "box", (.6, .01, .6, 0), (0, y, .85), mat="none", mu=.05) for y in (-.32, .32)]


def _fin(b, n):
    def m(t):
        q = b + n * 6 * t
        r = math.radians(q)
        return (.47 * math.sin(r), 0, .85 + .47 * math.cos(r)), (0, q, 0)
    return m


@station("rods", "a Rod Forest", "gap", [.12, .20, .28, .38], "Gap {cm} cm", top=1.75)
def _(k):
    g = (k or .22) + .06
    I = [i for i in range(-3, 4) if abs(g * i) < .6]
    return [P("capsule", (.03, .3), (g * i + .5 * g * (j % 2), g * j, .32), mat="chrome", mu=.15) for i in I for j in I if len(I) < 7 or (i + j) % 2]


@station("slot", "Two Leaning Walls", "gap", [.08, .15, .24, .34], "Gap {cm} cm", top=1.9)
def _(k):
    g = (k or .2) / 2
    return [P("box", (.035, .4, .42, .015), (s * (g + .035 + .18), 0, .62), (0, s * 23, 0), "marble", .2) for s in (-1, 1)]


@station("logroll", "a Rolling Log", "rpm", [0, 30, 90, 240], "{k} RPM", top=1.6, T=3.8)
def _(k):
    return [log(.33, .42, (0, 0, .6), rpm=70 if k is None else k, mu=.7)]


@station("wrecker", "a Wrecking Ball", "size", [.10, .18, .28, .38], "Ball {cm} cm", top=1.1, T=3.6)
def _(k):
    r = k or .24

    def m(t, d):
        a = 80 * math.cos(3.1 * max(0, t - .8))
        q = math.radians(a)
        return (-math.sin(q) * d, 0, 2.35 - math.cos(q) * d), (0, a, 0)
    return [P("cyl", (.3, .12, .02), (0, 0, .12), mat="marble", mu=.5), P("sphere", (r,), (0, 0, 0), mat="steel", mu=.3, move=lambda t: m(t, 1.8)),
            P("cyl", (.012, .85, .002), (0, 0, 0), mat="chrome", move=lambda t: m(t, .85))]


@station("cutter", "a Steel Wire", "size", [.008, .02, .05, .10], "Wire {mm} mm", top=1.8)
def _(k):
    return [P("capsule", (k or .02, .55), (0, 0, .85), (90, 0, 0), "chrome", .25)] + [P("cyl", (.035, .45, .01), (0, y, .43), mat="steel") for y in (-.55, .55)]


@station("carousel", "a Carousel", "rpm", [5, 20, 60, 140], "{k} RPM", top=1.5, T=4.4)
def _(k):
    n = 30 if k is None else k
    return [P("cyl", (.62, .04, .015), (0, 0, .2), mat="marble", mu=.5, move=spin((0, 0, .2), 2, n)), P("cyl", (.09, .3, .015), (0, 0, .5), mat="chrome")] + \
           [P("sphere", (.12,), (0, 0, 0), mat="marble", mu=.4, move=_orbit(.44, i * math.pi / 2, n, .36)) for i in range(4)]


@station("trapdoor", "a Trap Door", "speed", [.3, 1, 3, 8], "{k} m/s", top=1.15, T=3.8)
def _(k):
    v = 2 if k is None else k

    def m(s):
        return lambda t: ((s * (.23 + min(.5, max(0, t - 1.2) * v)), 0, .75), (0, 0, 0))
    return [P("box", (.23, .4, .035, .012), (s * .23, 0, .75), mat="marble", mu=.4, move=m(s)) for s in (-1, 1)]


@station("domeclimb", "a Moving Wall", "speed", [.3, .8, 1.6, 3], "{k} m/s", top=1.0, T=3.8)
def _(k):
    v = 1 if k is None else k
    return [P("box", (.62, .34, .05, .02), (0, 0, .25), mat="marble", mu=.35),
            P("box", (.05, .32, .3, .02), (0, 0, .62), mat="steel", mu=.3, move=lambda t: ((-.62 + min(1.2, max(0, t - 1) * v), 0, .62), (0, 0, 0)))]


@station("stilts", "Four Poles", "gap", [.10, .18, .26, .36], "Gap {cm} cm", top=1.75)
def _(k):
    g = (k or .2) / 2 + .05
    return [P("capsule", (.05, .4), (x * g, y * g, .42), mat="marble", mu=.3) for x in (-1, 1) for y in (-1, 1)]


@station("catapult", "a Catapult", "speed", [2, 4, 7, 10], "{k} m/s", top=.95, reach=.13, T=4.0)
def _(k):
    v = 6 if k is None else k

    def m(d, dz):
        def f(t):
            a = 12 - min(75.0, max(0.0, t - 1.1) * math.degrees(v / .8))
            r = math.radians(a)
            return (.45 - d * math.cos(r) + dz * math.sin(r), 0, .3 + d * math.sin(-r) + dz * math.cos(r) + .1), (0, -a, 0)
        return f
    return [P("box", (.45, .1, .03, .01), (0, 0, 0), mat="marble", mu=.4, move=m(.45, 0)), P("ring", (.17, .03), (0, 0, 0), mat="chrome", move=m(.72, .06)),
            P("box", (.17, .17, .02, .01), (0, 0, 0), mat="marble", mu=.5, move=m(.72, 0)), log(.06, .2, (.45, 0, .36), "steel")]


# ---------------------------------------------------------------- what meets the station
def mix(*a):
    return int(hashlib.md5("|".join(map(str, a)).encode()).hexdigest()[:8], 16)


def soft_ball(w, z, R=.33, soft=50, x=.02, y=0.0, mat="red", h=None):
    b = S.ball(R)
    w.add_body(b["inside"], b["size"], R / 6.2, soft, b["v"], b["n"], (x, y, z + R), mat=mat)
    return [b["f"]]


def sheet(w, z, soft=50, mat="gold", half=.42):
    b = S.block(half, half, .05, .035, 34)
    w.add_body(b["inside"], b["size"], .058, soft, b["v"], b["n"], (.01, .01, z + .1), (0, 0, 45), mat=mat)
    return [b["f"]]


def hairy(w, z, n=1000, length=.24, stiff=.12, mat="teal"):
    b = S.ball(.25)
    i = w.add_body(b["inside"], b["size"], .083, 0, b["v"], b["n"], (.02, .01, z + .45), mat=mat)
    Q, N = S.spots(b, n)
    w.add_hair(i, Q, N, length, stiff=stiff, back=.02 * (length / .24) * (stiff / .12))
    return [b["f"]]


def balls(w, z, reach, n=300, r=.038, bounce=.35):
    d = 2.12 * r
    k = max(1, int(2 * reach / d))
    g = np.random.default_rng(n)
    Q = []
    for i in range(n):
        lz, q = divmod(i, k * k)
        Q.append(((q % k - (k - 1) / 2) * d + .01, (q // k - (k - 1) / 2) * d, z + r + lz * d))
    Q = np.array(Q) + g.normal(0, .02 * r, (n, 3))
    w.add_balls(Q, r, bounce=bounce)


def cubes(w, z, n=8, h=.09, mat="gold"):
    b = S.block(h, h, h, .016, 6)
    k = round(n ** (1 / 3))
    d = 2.06 * h
    f = []
    for i in range(n):
        p = (np.array([i % k, i // k % k, i // k // k]) - np.array([(k - 1) / 2, (k - 1) / 2, 0])) * d
        w.add_body(b["inside"], b["size"], h * .61, 0, b["v"], b["n"], (p[0] + .013, p[1] + .007, z + h + p[2]), weight=.2, mat=mat)
        f.append(b["f"])
    return f


GRAV = [1.62, 3.71, 9.81, 24.8]
PLANET = {1.62: "Moon", 3.71: "Mars", 9.81: "Earth", 24.8: "Jupiter"}
SOFT5, HAIR4 = [0, 25, 50, 75, 100], [10, 100, 1000, 10000]
# thing: {setting: (levels, label)}
ACTS = {
    "soft":  {"softness": (SOFT5, "Softness {k}%"), "size": ([.18, .26, .34, .44], "Ball {cm} cm"), "gravity": (GRAV, "Gravity: {planet}"),
              "height": ([.2, .5, 1.0, 1.5], "Drop {k} m"), "number": ([1, 3, 5, 9], "{k} Soft Balls")},
    "sheet": {"softness": (SOFT5, "Softness {k}%"), "size": ([.2, .3, .42, .55], "Sheet {cm} cm")},
    "hairy": {"hairs": (HAIR4, "{k:,} Brushes"), "length": ([.08, .16, .26, .38], "Brush {cm1} cm"), "stiffness": ([.02, .05, .12, .3], "Stiffness {pct}%")},
    "balls": {"number": ([10, 100, 400, 1000], "{k:,} Balls"), "size": ([.025, .04, .065, .10], "Balls {mm2} mm"), "bounce": ([0, .4, .7, .95], "Bounce {pct1}%"),
              "gravity": (GRAV, "Gravity: {planet}"), "grip": ([0, .1, .4, 1.2], "Friction {pct1}%")},
    "cubes": {"number": ([1, 8, 27, 64], "{k} Cubes"), "grip": ([0, .1, .4, 1.2], "Friction {pct1}%"), "gravity": (GRAV, "Gravity: {planet}")},
}
KNOBBED = ("soft", "hairy", "balls", "cubes")                # these also meet the station's own setting


def ideas():
    """every idea of the library: (key, station, thing, setting)"""
    out = []
    for s, q in STATIONS.items():
        for thing, sets in ACTS.items():
            out += [(f"{s}|{thing}|{v}", s, thing, v) for v in sets]
            if q["knob"] and thing in KNOBBED:
                out.append((f"{s}|{thing}|station", s, thing, "station"))
    return out


def levels(key):
    s, thing, var = key.split("|")
    if var == "station":
        return STATIONS[s]["levels"], STATIONS[s]["label"]
    return ACTS[thing][var]


def words(lab, k):
    if k == 1 and lab.startswith(("{k} ", "{k:,} ")) and lab.split(" ", 1)[1][:1].isupper() and lab.endswith("s") and "/" not in lab:
        return lab.format(k=1)[:-3] + "y" if lab.endswith("ies") else lab.format(k=1)[:-1]
    return lab.format(k=k, cm=round(200 * k) if k < 5 else k, cm1=round(100 * k) if k < 5 else k, mm=round(2000 * k) if k < 5 else k, mm2=round(2000 * k) if k < 5 else k,
                      pct=round(100 * k / .3) if k < 5 else k, pct1=round(100 * k) if k < 5 else k, planet=PLANET.get(k, k))


def make(key, k, fps=30, light=False):
    """one round of an idea -> (world, faces of the bodies, seconds, picture facts). light = coarse, for the checks"""
    s, thing, var = key.split("|")
    q = STATIONS[s]
    knob = k if var == "station" else None
    stands = [P("box", (.75, .75, 1.0, .05), (0, 0, -1.0), (0, 0, 45), "granite"), P("cyl", (.8, 1.0, .05), (0, 0, -1.0), mat="granite"),
              P("box", (.75, .75, 1.0, .05), (0, 0, -1.0), (0, 0, 45), "marble"), P("cyl", (.8, 1.0, .05), (0, 0, -1.0), mat="marble")]
    prims = q["fn"](knob) + [stands[mix(s, thing) % 4]]
    if var == "grip":
        for p in prims:
            p["mu"] = k
    w = World(prims, fps=fps, sub=16 if light else 20, mu=k if var == "grip" else .25)
    if var == "gravity":
        w.g = k
    if var == "wind" and k:
        w.force = lab_more.wind(k)
    if var == "magnet" and k:
        w.force = lab_more.magnet(k, (0, 0, q["top"] * .45))
    colours = ["red", "blue", "green", "purple", "teal", "orange", "pink", "yellow"]
    c = colours[mix(key) % 8]
    z = q["top"] - (.35 if thing == "soft" else .1)
    faces, pic = [], {}
    if thing == "soft":
        z += .3
        if var == "height":
            z = q["top"] - .6 + k
        n = k if var == "number" else 1
        R = k if var == "size" else .33 if n == 1 else .2
        for i in range(n):
            a = i * 2.4
            faces += soft_ball(w, z + i * .3 if n > 1 else z, R, k if var == "softness" else 60, .02 + (.09 * math.cos(a) if n > 1 else 0), .09 * math.sin(a) if n > 1 else 0, c)
    elif thing == "sheet":
        if var == "height":
            z = q["top"] - .7 + k
        faces = sheet(w, z + .2, k if var == "softness" else 70, c if c != "yellow" else "gold", k if var == "size" else .42)
    elif thing == "hairy":
        n = k if var == "hairs" else 1000
        faces = hairy(w, z, min(n, 1500) if light and var != "hairs" else n, k if var == "length" else .24, k if var == "stiffness" else .12, c)
        pic["hair"] = dict(r=.0065 if n <= 100 else .0042 if n <= 1000 else .003, mat="hair:" + c)
    elif thing == "balls":
        n = k if var == "number" else 300
        r = k if var == "size" else .038
        balls(w, z, q["reach"], n if var != "size" else max(12, min(700, int(300 * (.038 / r) ** 3))), r, k if var == "bounce" else .35)
        pic["balls"] = dict(r=r, mats=["metal:" + c])
    else:
        faces = cubes(w, z, k if var == "number" else 27, .09 if var != "number" or k < 60 else .075, "gold" if c in ("yellow", "orange") else c)
    return w, faces, q["T"], pic


def calm(w, t):
    """the round is over: nothing moves any more, or everything is gone"""
    if t < 1.4:
        return False
    up = w.x[:, 2] > -.55
    seen = up & (np.abs(w.x[:, 0]) < 2.1)
    if seen.mean() < .04:                                    # an empty stage is boring: next round
        return True
    if any(p["move"] for p in w.prims):
        return False
    return float(np.sqrt((w.v[up] ** 2).sum(1)).max()) < .12


import lab_more  # noqa: E402  (adds more stations, wind and magnet)
import lab_new  # noqa: E402  (38 more machines)
