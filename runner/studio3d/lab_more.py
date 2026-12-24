"""Second set of stations for the "lab" style, and the forces wind and magnet. Imported by lab_scenes.py."""
import math

import numpy as np

from lab_scenes import ACTS, GRAV, RPM, P, _orbit, log, spin, station

GRIP = ([0, .1, .4, 1.2], "Friction {pct1}%")
WIND = ([0, 20, 50, 100], "Wind {k} km/h")
ACTS["soft"].update(grip=GRIP, wind=WIND)
ACTS["sheet"].update(wind=WIND, gravity=(GRAV, "Gravity: {planet}"), height=([.2, .5, 1.0, 1.5], "Drop {k} m"))
ACTS["hairy"].update(gravity=(GRAV, "Gravity: {planet}"), wind=WIND)
ACTS["balls"].update(magnet=([0, 20, 60, 200], "Magnet Force {k}"), wind=WIND)
ACTS["cubes"].update(magnet=([0, 20, 60, 200], "Magnet Force {k}"))


def wind(kmh):
    """air drag towards the speed of the wind, blowing from left to right"""
    u = kmh / 3.6

    def f(w, t, dt):
        rel = u - w.v[:, 0]
        w.v[:, 0] += np.where(w.x[:, 2] > -.1, .006 * rel * np.abs(rel) * dt, 0) * (w.w > 0)
    return f


def magnet(force, at):
    """pull towards a point of the station, weaker with distance"""
    at = np.asarray(at, float)

    def f(w, t, dt):
        d = at - w.x
        q = (d * d).sum(1) + .04
        w.v += (d / np.sqrt(q)[:, None]) * np.minimum(60.0, .06 * force / q)[:, None] * dt * (w.w > 0)[:, None]
    return f


def posts(R, z, n=4, r=.03, a0=45):
    return [P("cyl", (r, z / 2, .008), (R * math.cos(a), R * math.sin(a), z / 2), mat="chrome") for a in np.radians(a0 + np.arange(n) * 360 / n)]


@station("twofunnels", "Two Funnels", "gap", [.14, .19, .24, .32], "Holes {cm} cm", top=2.15, T=4.4)
def _(k):
    r = k or .22
    return [P("funnel", (r, .5, .2, .02), (0, 0, z), mat="glass", mu=.12) for z in (1.6, .75)]


@station("stairsround", "Turning Steps", "rpm", [2, 8, 20, 50], "{k} RPM", top=1.9, T=5.0)
def _(k):
    n = 10 if k is None else k
    return [P("box", (.24, .13, .03, .01), (0, 0, 0), mat="marble", mu=.35, move=_orbit(.33, math.radians(i * 45), n, .25 + .17 * i)) for i in range(8)] + \
           [P("cyl", (.07, .85, .01), (0, 0, .85), mat="chrome")]


@station("domino", "Falling Slabs", "speed", [1, 3, 6, 10], "{k} m/s", top=1.35, T=4.0)
def _(k):
    v = 3 if k is None else k

    def m(i):
        def f(t):
            a = min(72.0, max(0.0, t - 1.0 - .22 * i) * math.degrees(v / .5))
            r = math.radians(a)
            return (-.5 + .25 * i + .3 * math.sin(r), 0, .02 + .3 * math.cos(r)), (0, a, 0)
        return f
    return [P("box", (.03, .3, .3, .01), (0, 0, 0), mat="marble", mu=.3, move=m(i)) for i in range(5)]


@station("pistons", "Six Pistons", "speed", [.3, 1, 2.5, 5], "{k} Hz", top=1.2, T=4.4)
def _(k):
    n = 1.2 if k is None else k
    return [P("cyl", (.15, .3, .02), (0, 0, 0), mat="marble" if (i + j) % 2 else "steel", mu=.35,
              move=(lambda x, y, q: lambda t: ((x, y, .3 + .14 * math.sin(2 * math.pi * n * t + q)), (0, 0, 0)))((i - 1) * .32, (j - .5) * .32, (i + 2 * j) * 1.9))
            for i in range(3) for j in range(2)]


@station("screw", "a Steel Screw", "rpm", [10, 40, 100, 240], "{k} RPM", top=1.15, T=4.4)
def _(k):
    n = 60 if k is None else k
    return [P("box", (.05, .24, .03, .01), (0, 0, 0), mat="steel", mu=.4, move=(lambda x, a: lambda t: ((x, 0, .42), (a + n * 6 * t, 0, 0)))(-.6 + .1 * i, 40 * i)) for i in range(13)] + \
           [P("cyl", (.05, .66, .01), (0, 0, .42), (0, 90, 0), "chrome")]


@station("balance", "a Tipping Plate", "deg", [4, 10, 20, 40], "Tilt {k}°", top=1.4, T=4.6)
def _(k):
    a = 14 if k is None else k
    return [P("cyl", (.5, .035, .015), (0, 0, .6), mat="marble", mu=.3, move=lambda t: ((0, 0, .6), (a * math.sin(1.7 * t), a * math.cos(1.7 * t) * min(1, t), 0))),
            P("cone", (.2, .03, .27), (0, 0, .28), mat="steel")]


@station("pinwheel", "Four Turning Discs", "rpm", [0, 30, 90, 200], "{k} RPM", top=1.4, T=4.2)
def _(k):
    n = 50 if k is None else k
    return [P("cyl", (.28, .04, .012), (x * .3, y * .3, .4), mat="marble", mu=.55, move=spin((x * .3, y * .3, .4), 2, n * x * y)) for x in (-1, 1) for y in (-1, 1)] + \
           [P("cyl", (.04, .18, .005), (x * .3, y * .3, .18), mat="chrome") for x in (-1, 1) for y in (-1, 1)]


@station("jaws", "Steel Jaws", "speed", [.2, .6, 1.5, 4], "{k} m/s", top=1.3, T=4.2)
def _(k):
    v = .8 if k is None else k
    x = lambda t: max(.10, .55 - max(0, t - 1.0) * v)                                                             # noqa: E731
    return [P("cone", (.09, .012, .14), (0, 0, 0), mat="steel", mu=.4, move=(lambda s, y, z: lambda t: ((s * (x(t) + .14), y, z), (0, -90 * s, 0)))(s, y, z))
            for s in (-1, 1) for y in (-.2, 0, .2) for z in (.2, .42)] + \
           [P("box", (.05, .34, .3, .02), (0, 0, 0), mat="marble", move=(lambda s: lambda t: ((s * (x(t) + .32), 0, .32), (0, 0, 0)))(s)) for s in (-1, 1)]


@station("arch", "a Stone Arch", "gap", [.2, .3, .42, .55], "Arch {cm} cm", top=1.75)
def _(k):
    r = (k or .36) / 2 + .1
    return [P("sphere", (.105,), (r * math.cos(a), 0, .12 + 1.15 * math.sin(a)), mat="marble", mu=.3) for a in np.radians(np.linspace(0, 180, 19))]


@station("comb", "a Giant Comb", "gap", [.06, .12, .20, .30], "Teeth {cm} cm", top=1.7)
def _(k):
    g = (k or .14) + .06
    return [P("capsule", (.03, .32), (g * i, .05, .75), (75, 0, 0), "chrome", .2) for i in range(-6, 7) if abs(g * i) < .62] + \
           [P("box", (.68, .05, .06, .02), (0, .42, .66), mat="marble")]


@station("cradle", "Hanging Balls", "gap", [.02, .08, .16, .26], "Gap {cm} cm", top=1.8)
def _(k):
    g = (k or .1) + .24
    return [P("sphere", (.12,), (g * (i - 1), g * (j - 1), .8), mat="steel", mu=.25) for i in range(3) for j in range(3)] + \
           [P("cyl", (.008, .34, .001), (g * (i - 1), g * (j - 1), .36), mat="chrome") for i in range(3) for j in range(3)]


@station("blade", "a Steel Blade", "deg", [0, 20, 45, 70], "Tilt {k}°", top=1.75)
def _(k):
    a = 0 if k is None else k
    return [P("box", (.008, .45, .3, .002), (0, 0, .8), (0, a, 0), "steel", .2), P("cyl", (.05, .25, .01), (0, .4, .25), mat="chrome"), P("cyl", (.05, .25, .01), (0, -.4, .25), mat="chrome")]


@station("wave", "a Marble Wave", "speed", [0, .5, 1.5, 4], "{k} Hz", top=1.2, T=4.4)
def _(k):
    n = .8 if k is None else k
    return [P("cyl", (.075, .34, .01), (0, 0, 0), mat="marble", mu=.45, move=(lambda i: lambda t: ((-.6 + .15 * i, 0, .4 + .12 * math.sin(2 * math.pi * n * t - i * .8)), (90, 0, 0)))(i)) for i in range(9)]


@station("turnstile", "a Turnstile", "rpm", [4, 15, 45, 120], "{k} RPM", top=1.7, T=4.2)
def _(k):
    n = 25 if k is None else k
    return [P("box", (.55, .02, .22, .01), (0, 0, .5), (0, 0, a), "marble", .3, move=spin((0, 0, .5), 2, n, (0, 0, a))) for a in (0, 90)] + \
           [P("cyl", (.05, .42, .01), (0, 0, .42), mat="chrome"), P("cyl", (.62, .035, .01), (0, 0, .1), mat="marble", mu=.3)]


@station("sieve", "a Shaking Sieve", "speed", [0, 1, 3, 7], "{k} Hz", top=1.3, T=4.6)
def _(k):
    n = 2 if k is None else k
    m = lambda dx, dy, r: (lambda t: ((dx + .1 * math.sin(2 * math.pi * n * t), dy, .7), r))                       # noqa: E731
    return [P("capsule", (.025, .45), (0, 0, 0), mat="chrome", mu=.2, move=m(.17 * i, 0, (90, 0, 0))) for i in range(-3, 4)] + \
           [P("box", (.56, .03, .09, .015), (0, 0, 0), mat="marble", mu=.2, move=m(0, s * .45, (0, 0, 0))) for s in (-1, 1)] + \
           [P("box", (.03, .45, .09, .015), (0, 0, 0), mat="marble", mu=.2, move=m(s * .6, 0, (0, 0, 0))) for s in (-1, 1)]


@station("lift", "an Elevator", "speed", [.4, 1, 2, 4], "{k} m/s", top=.75, T=4.4)
def _(k):
    v = 1.2 if k is None else k
    z = lambda t: .1 + .5 * (1 - math.cos(max(0, t - .8) * v * 2))                                                # noqa: E731
    return [P("cyl", (.4, .05, .015), (0, 0, 0), mat="marble", mu=.5, move=lambda t: ((0, 0, z(t)), (0, 0, 0))),
            P("ring", (.56, .05), (0, 0, 1.15), mat="chrome", mu=.2)] + posts(.56, 1.15)


@station("bumpers", "Steel Bumpers", "gap", [.10, .18, .28, .40], "Gap {cm} cm", top=1.7)
def _(k):
    g = (k or .22) / 2 + .14
    return [P("ring", (.12, .035), (g * math.cos(a), g * math.sin(a), .5), (90, 0, math.degrees(a)), "gold", .15) for a in np.radians([0, 60, 120, 180, 240, 300])] + \
           [P("cyl", (.03, .19, .005), (g * math.cos(a), g * math.sin(a), .19), mat="chrome") for a in np.radians([0, 60, 120, 180, 240, 300])]


@station("ferris", "a Ferris Wheel", "rpm", [3, 10, 30, 80], "{k} RPM", top=2.05, reach=.13, T=5.0)
def _(k):
    n = 12 if k is None else k

    def m(b):
        def f(t):
            q = math.radians(b + 6 * n * t)
            return (.6 * math.sin(q), 0, .95 + .6 * math.cos(q)), (0, 0, 0)
        return f
    return [P("funnel", (.10, .20, .07, .02), (0, 0, 0), mat="gold", mu=.4, move=m(60 * i)) for i in range(6)] + \
           [P("cyl", (.09, .02, .005), (0, 0, 0), mat="gold", mu=.4, move=(lambda g: lambda t: ((g(t)[0][0], 0, g(t)[0][2] - .07), (0, 0, 0)))(m(60 * i))) for i in range(6)] + \
           [P("ring", (.6, .012), (0, y, .95), (90, 0, 0), "chrome") for y in (-.24, .24)]


@station("plinko", "a Peg Pyramid", "gap", [.10, .16, .24, .34], "Gap {cm} cm", top=2.0, T=4.4)
def _(k):
    g = (k or .2) + .08
    return [P("sphere", (.05,), (g * (i - r / 2), g * (j - r / 2), 1.35 - .3 * r), mat="steel", mu=.2) for r in range(4) for i in range(r + 1) for j in range(r + 1)]


@station("vortex", "a Spinning Bowl", "rpm", RPM, "{k} RPM", top=1.5, T=4.4)
def _(k):
    n = 90 if k is None else k
    return [P("funnel", (.2, .62, .17, .03), (0, 0, .34), mat="marble", mu=.5, move=spin((0, 0, .34), 2, n)),
            P("cyl", (.2, .03, .01), (0, 0, .17), mat="steel", mu=.5, move=spin((0, 0, .17), 2, n)), P("cyl", (.06, .08, .01), (0, 0, .07), mat="chrome")] + \
           [P("capsule", (.02, .22), (0, 0, 0), mat="chrome", mu=.4, move=(lambda a: lambda t: ((.42 * math.cos(a + n * math.pi / 30 * t), .42 * math.sin(a + n * math.pi / 30 * t), .37),
                                                                                              (0, 52, math.degrees(a) + 6 * n * t)))(i * math.pi / 2)) for i in range(4)]


@station("guillotine", "a Falling Block", "size", [.5, 1, 1.6, 2.2], "Drop {k} m", top=.55, T=3.6)
def _(k):
    h = 1.4 if k is None else k
    z = lambda t: max(.16, .16 + h - 4.9 * max(0, t - .9) ** 2)                                                   # noqa: E731
    return [P("cyl", (.45, .04, .015), (0, 0, .04), mat="marble", mu=.4), P("box", (.3, .3, .12, .02), (0, 0, 0), mat="steel", mu=.4, move=lambda t: ((0, 0, z(t) + .06), (0, 0, 45)))]


@station("maze", "Four Shelves", "gap", [.16, .24, .34, .46], "Holes {cm} cm", top=2.1, T=4.8)
def _(k):
    g = k or .3
    out = []
    for i, z in enumerate((1.6, 1.2, .8, .4)):
        x = .2 if i % 2 else -.2
        out += [P("box", ((x + .62 - g / 2) / 2, .3, .025, .01), ((-.62 + x - g / 2) / 2, 0, z), (0, 7, 0), "marble", .15),
                P("box", ((.62 - x - g / 2) / 2, .3, .025, .01), ((.62 + x + g / 2) / 2, 0, z), (0, -7, 0), "marble", .15)]
    return out


@station("trampoline", "a Net of Springs", "speed", [1, 2, 4, 8], "{k} Hz", top=1.3, T=4.4)
def _(k):
    n = 2 if k is None else k
    return [P("sphere", (.09,), (0, 0, 0), mat="gold", mu=.4, move=(lambda x, y: lambda t: ((x, y, .4 + .13 * math.sin(2 * math.pi * n * t) * math.exp(-3 * (x * x + y * y))), (0, 0, 0)))(.19 * i, .19 * j))
            for i in range(-2, 3) for j in range(-2, 3)]


@station("rockets", "Rising Cones", "speed", [.3, .8, 2, 5], "{k} m/s", top=.95, T=4.0)
def _(k):
    v = 1.2 if k is None else k
    z = lambda t: -.1 + min(.55, max(0, t - 1.0) * v)                                                              # noqa: E731
    return [P("holed", (.6, .6, .04, .015, .05), (0, 0, .42), (0, 0, 45), "marble", .35)] + \
           [P("cone", (.1, .01, .3), (0, 0, 0), mat="steel", mu=.3, move=(lambda x, y: lambda t: ((x, y, z(t) + .15), (0, 0, 0)))(.26 * i, .26 * j)) for i in (-1, 0, 1) for j in (-1, 0, 1)]


@station("ringstack", "a Tower of Rings", "gap", [.20, .27, .34, .46], "Rings {cm} cm", top=2.0, T=4.0)
def _(k):
    r = (k or .32) + .05
    return [P("ring", (r, .05), (0, 0, .1 + .22 * i), (12 if i % 2 else -12, 0, 0), "gold" if i % 2 else "chrome", .2) for i in range(7)]
