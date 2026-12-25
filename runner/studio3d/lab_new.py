"""Third set of stations for the "lab" style: 38 machines. Imported by lab_scenes.py.
UP3 hang in the air (can be the first floor of two), LOW3 stand low (can be the ground floor)."""
import math

import numpy as np

from lab_scenes import RPM, P, log, spin, station

UP3 = ["gears", "fan", "crusher", "iris", "pendulums", "scissors", "web", "claw", "hammock", "blinds", "swingrings", "gyro", "whisks", "slicer", "slideholes"]
LOW3 = ["millstones", "flippers", "piano", "flower", "escalator", "rake", "steamroller", "drill", "crown", "volcano", "dice", "halfpipe", "pushers", "drawbridge", "cake", "flails",
        "mushrooms", "spring", "rockbowl"]
TAU = 2 * math.pi
S, C = math.sin, math.cos


def _bar(p, q):
    """middle and turn of a bar from p to q"""
    d = [q[i] - p[i] for i in range(3)]
    n = math.sqrt(sum(x * x for x in d))
    return tuple((p[i] + q[i]) / 2 for i in range(3)), (0, math.degrees(math.acos(max(-1, min(1, d[2] / n)))), math.degrees(math.atan2(d[1], d[0])))


def bar(p, q, r, mat="chrome", mu=.25):
    m, a = _bar(p, q)
    return P("capsule", (r, math.dist(p, q) / 2), m, a, mat, mu)


def mbar(f, r, mat="chrome", mu=.3):
    """moving bar: f(t) -> its two ends (always the same distance)"""
    return P("capsule", (r, math.dist(*f(0)) / 2), (0, 0, 0), mat=mat, mu=mu, move=lambda t: _bar(*f(t)))


def wheel(cx, cz, R, b, rpm, size, mat, mu=.4, kind="box", y=0, tilt=0):
    """a part on the rim of a wheel that turns about y"""
    def m(t):
        q = math.radians(b + rpm * 6 * t)
        return (cx + R * S(q), y, cz + R * C(q)), (0, b + rpm * 6 * t + tilt, 0)
    return P(kind, size, (0, 0, 0), mat=mat, mu=mu, move=m)


# ---------------------------------------------------------------- machines in the air
@station("gears", "Two Giant Gears", "rpm", [2, 10, 30, 80], "{k} RPM", T=4.6)
def _(k):
    n = 16 if k is None else k
    out = []
    for s in (-1, 1):
        out.append(log(.22, .24, (s * .36, 0, .8), rpm=s * n, mu=.6))
        out += [wheel(s * .36, .8, .26, 45 * i + (22.5 if s > 0 else 0), s * n, (.045, .24, .075, .012), "gold" if s > 0 else "steel", .6) for i in range(8)]
    return out


@station("fan", "a Giant Fan", "rpm", [0, 40, 120, 300], "{k} RPM", T=4.0)
def _(k):
    n = 70 if k is None else k

    def m(b):
        def f(t):
            q = math.radians(b + n * 6 * t)
            return (.33 * C(q), .33 * S(q), .8), (24, 0, math.degrees(q))
        return f
    return [P("box", (.27, .13, .014, .006), (0, 0, 0), mat="steel", mu=.3, move=m(90 * i)) for i in range(4)] + [P("sphere", (.10,), (0, 0, .8), mat="gold", mu=.3)]


@station("crusher", "Spiked Rollers", "rpm", [2, 12, 40, 100], "{k} RPM", T=4.6)
def _(k):
    n = 20 if k is None else k
    out = []
    for s in (-1, 1):
        out.append(log(.15, .36, (s * .32, 0, .8), "steel", rpm=s * n, mu=.6))
        out += [wheel(s * .32, .8, .20, 60 * i + 30 * (j % 2) + (30 if s > 0 else 0), s * n, (.05, .008, .07), "chrome", .5, "cone", (j - 1) * .24) for i in range(6) for j in range(3)]
    return out


@station("iris", "a Steel Iris", "speed", [.2, .6, 1.5, 3], "{k} Hz", T=4.6)
def _(k):
    n = .5 if k is None else k

    def m(i):
        a = i * TAU / 8

        def f(t):
            d = .33 + .06 + .17 * (1 - C(TAU * n * t))
            return (d * C(a), d * S(a), .78 + .024 * (i % 2)), (0, 0, math.degrees(a))
        return f
    return [P("box", (.33, .17, .011, .005), (0, 0, 0), mat="gold" if i % 2 else "steel", mu=.3, move=m(i)) for i in range(8)]


@station("pendulums", "Three Pendulums", "speed", [.2, .5, 1, 2], "{k} Hz", T=4.4)
def _(k):
    n = .6 if k is None else k
    out = []
    for i, y in enumerate((-.24, 0, .24)):
        def e(t, i=i, y=y):
            a = .62 * math.cos(TAU * n * t + i * 2.1)
            return (0, y, 1.62), (.85 * S(a), y, 1.62 - .85 * C(a))
        out += [mbar(e, .012), P("sphere", (.13,), (0, 0, 0), mat=("gold", "steel", "marble")[i], mu=.3, move=lambda t, e=e: (e(t)[1], (0, 0, 0)))]
    return out + [bar((0, -.4, 1.62), (0, .4, 1.62), .025, "steel")]


@station("scissors", "Giant Scissors", "speed", [.2, .6, 1.4, 3], "{k} Cuts/s", top=1.6, T=4.4)
def _(k):
    n = .6 if k is None else k

    def m(s, d):                                             # d = place on the blade, seen from the screw
        def f(t):
            a = s * (7 + 15 * (1 + C(TAU * n * t)))
            r = math.radians(a)
            return (d * S(r), s * .024, .58 + d * C(r)), (0, a, 0)
        return f
    return [P("box", (.022, .24, .36, .008), (0, 0, 0), mat="steel", mu=.3, move=m(s, .33)) for s in (-1, 1)] + [log(.05, .29, (0, 0, .58), "gold")] + \
           [P("ring", (.10, .028), (0, 0, 0), mat="gold", mu=.3, move=(lambda s: lambda t: (m(s, -.17)(t)[0], (90, 0, 0)))(s)) for s in (-1, 1)]


@station("web", "a Steel Web", "gap", [.10, .16, .24, .36], "Web {cm} cm")
def _(k):
    g = k or .18
    n = max(4, min(12, round(1.6 / g)))
    out = [bar((.03 * C(a), .03 * S(a), .8), (.62 * C(a), .62 * S(a), .8), .014) for a in np.arange(n) * TAU / n]
    return out + [P("ring", (r, .014), (0, 0, .8), mat="chrome", mu=.2) for r in np.arange(g, .6, g)] + [P("ring", (.62, .035), (0, 0, .8), mat="gold", mu=.2)]


@station("claw", "a Steel Claw", "speed", [.1, .4, 1, 4], "{k} m/s", T=4.4)
def _(k):
    v = .5 if k is None else k

    def m(b):
        def f(t):
            a = math.radians(50 - min(62, math.degrees(max(0, t - .9) * v / .6)))
            return (.5 * C(b), .5 * S(b), 1.05), ((.5 - .55 * S(a)) * C(b), (.5 - .55 * S(a)) * S(b), 1.05 - .55 * C(a))
        return f
    return [mbar(m(b), .026, "gold" if i % 2 else "chrome") for i, b in enumerate(np.arange(10) * TAU / 10)] + [P("ring", (.53, .04), (0, 0, 1.06), mat="steel", mu=.2)]


@station("hammock", "a Swinging Hammock", "speed", [0, .3, .8, 1.6], "{k} Hz", T=4.6)
def _(k):
    n = .5 if k is None else k

    def m(q):
        def f(t):
            a = q + .5 * S(TAU * n * t)
            return (.6 * S(a), 0, 1.35 - .6 * C(a)), (90, 0, 0)
        return f
    return [P("capsule", (.03, .36), (0, 0, 0), mat="gold" if i % 2 else "chrome", mu=.3, move=m(q)) for i, q in enumerate(np.linspace(-1.05, 1.05, 11))]


@station("blinds", "Turning Blinds", "rpm", [1, 6, 20, 60], "{k} RPM", T=4.4)
def _(k):
    n = 9 if k is None else k
    return [P("box", (.115, .36, .014, .006), (.25 * i, 0, .8), mat="marble" if i % 2 else "steel", mu=.3, move=spin((.25 * i, 0, .8), 1, n * (1 if i % 2 else -1))) for i in range(-2, 3)]


@station("swingrings", "Swinging Rings", "speed", [0, .3, .8, 1.8], "{k} Hz", top=1.95, T=4.2)
def _(k):
    n = .5 if k is None else k
    return [P("ring", (.38, .045), (0, 0, 0), mat=m, mu=.2, move=(lambda z, q: lambda t: ((.2 * S(TAU * n * t + q), 0, z), (0, 16 * S(TAU * n * t + q), 0)))(z, q))
            for z, q, m in ((1.3, 0, "gold"), (.95, 2.1, "chrome"), (.6, 4.2, "gold"))]


@station("gyro", "a Gyroscope", "rpm", [2, 12, 40, 110], "{k} RPM", T=4.4)
def _(k):
    n = 16 if k is None else k
    return [P("ring", (.55, .03), (0, 0, .82), mat="steel", mu=.25, move=lambda t: ((0, 0, .82), (n * 6 * t, 0, 0))),
            P("ring", (.44, .03), (0, 0, .82), mat="gold", mu=.25, move=lambda t: ((0, 0, .82), (0, 40 + n * 7.5 * t, 0))),
            P("ring", (.33, .03), (0, 0, .82), mat="chrome", mu=.25, move=lambda t: ((0, 0, .82), (90 - n * 9 * t, 0, 0))), P("sphere", (.09,), (0, 0, .82), mat="marble", mu=.3)]


@station("whisks", "Two Whisks", "rpm", RPM, "{k} RPM", T=4.2)
def _(k):
    n = 60 if k is None else k
    out = []
    for s in (-1, 1):
        for i in range(6):
            def e(t, u, s=s, i=i):
                a = i * TAU / 6 + s * n * TAU / 60 * t
                p = [(.02, 1.28), (.29, .92), (.03, .56)][u:u + 2]
                return [(s * .32 + r * C(a), r * S(a), z) for r, z in p]
            out += [mbar(lambda t, e=e: e(t, 0), .014), mbar(lambda t, e=e: e(t, 1), .014)]
    return out


@station("slicer", "a Giant Slicer", "gap", [.07, .13, .22, .34], "Gap {cm} cm")
def _(k):
    g = (k or .15) + .014
    n = int(.6 / g)
    return [P("box", (.007, .4, .12, .002), (g * i, 0, .8), mat="steel", mu=.15) for i in range(-n, n + 1)] + [P("box", (.66, .03, .14, .015), (0, s * .42, .8), mat="marble", mu=.3) for s in (-1, 1)]


@station("slideholes", "Sliding Holes", "speed", [.1, .4, 1, 2.5], "{k} Hz", T=4.8)
def _(k):
    n = .5 if k is None else k
    return [P("holed", (.55, .42, .03, .012, .30), (0, 0, z), mat=m, mu=.3, move=(lambda s, z: lambda t: ((s * .22 * C(TAU * n * t), 0, z), (0, 0, 0)))(s, z))
            for s, z, m in ((1, 1.0, "marble"), (-1, .68, "black"))]


# ---------------------------------------------------------------- machines on the ground
@station("millstones", "Two Millstones", "rpm", [3, 12, 35, 90], "{k} RPM", top=1.45, T=4.6)
def _(k):
    n = 18 if k is None else k

    def m(b):
        def f(t):
            q = b + n * 6 * t
            r = math.radians(q)
            return (.34 * C(r), .34 * S(r), .32), (0, 90, q)
        return f
    return [P("cyl", (.64, .04, .015), (0, 0, .04), mat="black", mu=.4), P("cyl", (.05, .33, .01), (0, 0, .33), mat="chrome")] + \
           [P("cyl", (.23, .09, .02), (0, 0, 0), mat="marble", mu=.5, move=m(180 * i)) for i in range(2)]


@station("flippers", "Pinball Flippers", "speed", [.4, 1, 2, 4], "{k} Hits/s", top=1.3, T=4.6)
def _(k):
    n = 1 if k is None else k
    lift = lambda t: max(0.0, S(TAU * n * (t - .9))) ** 2 if t > .9 else 0.0                                       # noqa: E731

    def e(s):
        def f(t):
            a = math.radians(-20 + 58 * lift(t))
            return (s * .58, 0, .38), (s * (.58 - .5 * C(a)), 0, .38 + .5 * S(a))
        return f

    def box(s):
        def f(t):
            a = -20 + 58 * lift(t)
            (x, y, z), (u, _, w) = e(s)(t)
            return ((x + u) / 2, 0, (z + w) / 2), (0, s * a, 0)
        return f
    return [P("box", (.27, .3, .04, .02), (0, 0, 0), mat="gold", mu=.4, move=box(s)) for s in (-1, 1)] + [log(.08, .31, (s * .58, 0, .38), "steel") for s in (-1, 1)] + \
           [P("box", (.06, .3, .16, .015), (s * .58, 0, .16), mat="marble", mu=.4) for s in (-1, 1)]


@station("piano", "Piano Hammers", "speed", [.4, 1, 2.2, 4.5], "{k} Hits/s", top=1.35, T=4.4)
def _(k):
    n = 1.2 if k is None else k

    def m(i, d, dz):
        def f(t):
            a = math.radians(3 + 24 * max(0, S(TAU * n * t - i * 1.05)))
            return (-.5 + .2 * i, .42 - d * C(a) - dz * S(a), .18 + d * S(a) + dz * C(a)), (-math.degrees(a), 0, 0)
        return f
    return [P("box", (.088, .42, .03, .012), (0, 0, 0), mat="black" if i % 2 else "marble", mu=.4, move=m(i, .42, 0)) for i in range(6)] + \
           [P("box", (.088, .08, .07, .02), (0, 0, 0), mat="gold", mu=.4, move=m(i, .72, .09)) for i in range(6)] + [P("box", (.62, .05, .12, .015), (0, .47, .12), mat="steel")]


@station("flower", "a Stone Flower", "speed", [.15, .4, 1, 3], "{k} m/s", top=1.25, T=4.6)
def _(k):
    v = .5 if k is None else k

    def m(b):
        def f(t):
            a = math.radians(8 + min(72, math.degrees(max(0, t - .8) * v / .45)))
            r = .19 + .24 * C(a)
            return (r * C(b), r * S(b), .13 + .24 * S(a)), (0, -math.degrees(a), math.degrees(b))
        return f
    return [P("box", (.24, .115, .02, .012), (0, 0, 0), mat="gold" if i % 2 else "marble", mu=.35, move=m(b)) for i, b in enumerate(np.arange(8) * TAU / 8)] + \
           [P("cyl", (.2, .06, .02), (0, 0, .07), mat="steel", mu=.4)]


@station("escalator", "an Escalator", "speed", [.1, .3, .7, 1.5], "{k} m/s", top=1.75, T=5.0)
def _(k):
    v = .35 if k is None else k
    L1, L2, L3 = math.hypot(1.2, .72), .72, 1.2

    def m(i):
        def f(t):
            s = (i * (L1 + L2 + L3) / 12 + v * t) % (L1 + L2 + L3)
            if s < L1:
                x, z = -.6 + 1.2 * s / L1, .08 + .72 * s / L1
            elif s < L1 + L2:
                x, z = .6, .80 - (s - L1)
            else:
                x, z = .6 - (s - L1 - L2), .08
            return (x, 0, z), (0, 0, 0)
        return f
    return [P("box", (.115, .32, .045, .012), (0, 0, 0), mat="steel" if i % 2 else "marble", mu=.6, move=m(i)) for i in range(12)]


@station("rake", "a Steel Rake", "speed", [.2, .5, 1.2, 2.5], "{k} Hz", top=1.25, T=4.6)
def _(k):
    n = .6 if k is None else k
    x = lambda t: -.42 * C(TAU * n * t)                                                                             # noqa: E731
    return [P("box", (.66, .4, .04, .015), (0, 0, .04), mat="marble", mu=.35), P("box", (.035, .4, .035, .01), (0, 0, 0), mat="gold", mu=.3, move=lambda t: ((x(t), 0, .42), (0, 0, 0)))] + \
           [P("capsule", (.022, .12), (0, 0, 0), mat="chrome", mu=.3, move=(lambda y: lambda t: ((x(t), y, .24), (0, 0, 0)))(y)) for y in np.linspace(-.36, .36, 7)]


@station("steamroller", "a Steam Roller", "speed", [.2, .6, 1.4, 3], "{k} m/s", top=1.0, T=4.8)
def _(k):
    v = .7 if k is None else k
    R = .27

    def x(t):
        s = max(0.0, t - .9) * v % 2.8
        return -.75 + (s if s < 1.4 else 2.8 - s)
    return [P("box", (.75, .4, .04, .015), (0, 0, .04), mat="marble", mu=.45),
            P("cyl", (R, .36, .02), (0, 0, 0), mat="steel", mu=.6, move=lambda t: ((x(t), 0, .10 + R), ("spin", "y", math.degrees((x(t) + .75) / R))))]


@station("drill", "a Giant Drill", "rpm", RPM, "{k} RPM", top=1.55, T=4.4)
def _(k):
    n = 60 if k is None else k

    def m(i):
        def f(t):
            q = 34 * i + n * 6 * t
            r, z = .36 * (1 - i / 21), .06 + .040 * i
            return (r * C(math.radians(q)), r * S(math.radians(q)), z), (0, 0, q)
        return f
    return [P("cone", (.36, .02, .42), (0, 0, .42), mat="steel", mu=.4, move=spin((0, 0, .42), 2, n))] + \
           [P("box", (.075, .10, .014, .006), (0, 0, 0), mat="gold", mu=.45, move=m(i)) for i in range(19)]


@station("crown", "a Stone Crown", "size", [.16, .26, .38, .52], "Crown {cm} cm", top=1.5)
def _(k):
    r = k or .32
    n = max(5, round(TAU * r / .21))
    return [P("cone", (.085, .01, .22), (r * C(a), r * S(a), .30), (0, 10, math.degrees(a)), "gold" if i % 2 else "marble", .3) for i, a in enumerate(np.arange(n) * TAU / n)] + \
           [P("cyl", (r + .11, .045, .02), (0, 0, .045), mat="black", mu=.35)]


@station("volcano", "a Stone Volcano", "speed", [1, 2.5, 4, 6], "{k} m/s", top=1.25, T=4.6)
def _(k):
    v = 3 if k is None else k

    def z(t):
        q = (t - .9) % 1.3 if t > .9 else 0
        return .12 + .42 * (min(1.0, q * v / .42) if q < .6 else max(0.0, 1 - (q - .6) * 2))
    return [P("funnel", (.60, .27, .22, .03), (0, 0, .24), mat="black", mu=.3), P("cyl", (.22, .05, .02), (0, 0, 0), mat="gold", mu=.4, move=lambda t: ((0, 0, z(t)), (0, 0, 0)))]


@station("dice", "a Spinning Cube", "rpm", RPM, "{k} RPM", top=1.45, T=4.2)
def _(k):
    n = 60 if k is None else k
    return [P("box", (.25, .25, .25, .025), (0, 0, .5), mat="marble", mu=.45, move=spin((0, 0, .5), 2, n, (45, 35, 0))), P("cyl", (.09, .06, .01), (0, 0, .05), mat="steel")]


@station("halfpipe", "a Half Pipe", "size", [.34, .46, .60, .78], "Pipe {cm} cm", top=1.6, reach=.12, T=4.6)
def _(k):
    r = k or .54
    out = []
    for q in np.linspace(-82, 82, 13):
        a = math.radians(q)
        out.append(P("box", (r * .135, .34, .025, .008), (r * S(a), 0, .06 + r - r * C(a)), (0, -q, 0), "marble", .15))
    return out


@station("pushers", "Four Pushers", "speed", [.3, .8, 2, 4], "{k} Hz", top=1.15, T=4.4)
def _(k):
    n = .8 if k is None else k

    def m(i):
        a = i * math.pi / 2

        def f(t):
            d = .30 + .26 * (.5 + .5 * C(TAU * n * t + (i % 2) * math.pi))
            return (d * C(a), d * S(a), .28), (0, 0, math.degrees(a))
        return f
    return [P("box", (.09, .17, .18, .025), (0, 0, 0), mat="gold" if i % 2 else "steel", mu=.35, move=m(i)) for i in range(4)] + [P("cyl", (.68, .045, .015), (0, 0, .045), mat="marble", mu=.35)]


@station("drawbridge", "a Drawbridge", "speed", [.2, .6, 1.5, 4], "{k} m/s", top=1.15, T=4.4)
def _(k):
    v = .8 if k is None else k

    def m(s):
        def f(t):
            a = min(1.25, max(0, t - 1) * v / .5)
            return (s * (.6 - .29 * C(a)), 0, .28 + .29 * S(a)), (0, s * math.degrees(a), 0)
        return f
    return [P("box", (.29, .34, .03, .012), (0, 0, 0), mat="marble", mu=.35, move=m(s)) for s in (-1, 1)] + [P("box", (.06, .36, .15, .015), (s * .66, 0, .15), mat="black", mu=.3) for s in (-1, 1)]


@station("cake", "a Turning Tower", "rpm", [0, 25, 80, 200], "{k} RPM", top=1.6, T=4.2)
def _(k):
    n = 45 if k is None else k
    return [P("cyl", (r, .09, .02), (0, 0, z), mat=m, mu=.55, move=spin((0, 0, z), 2, s * n)) for r, z, s, m in ((.62, .09, 1, "marble"), (.42, .28, -1, "gold"), (.22, .47, 1, "black"))]


@station("flails", "Four Flying Balls", "rpm", [5, 25, 70, 160], "{k} RPM", top=1.6, T=4.2)
def _(k):
    n = 35 if k is None else k
    out = [log(.07, .3, (0, 0, .62), "steel")]
    for i in range(4):
        out += [wheel(0, .62, .22, 90 * i, n, (.02, .20), "chrome", .3, "capsule"), wheel(0, .62, .44, 90 * i, n, (.125,), "gold" if i % 2 else "marble", .35, "sphere")]
    return out


@station("mushrooms", "a Ball Garden", "gap", [.04, .12, .22, .34], "Gap {cm} cm", top=1.5)
def _(k):
    g = (k or .14) + .22
    out = []
    for i in range(-2, 3):
        for j in range(-2, 3):
            x, y = g * (i + .5 * (j % 2)), g * j * .87
            if math.hypot(x, y) < .66:
                h = .24 + .13 * ((i * 2 + j) % 3)
                out += [P("sphere", (.11,), (x, y, h), mat=("marble", "gold", "black")[(i + j) % 3], mu=.35), P("cyl", (.035, h / 2, .005), (x, y, h / 2), mat="marble")]
    return out


@station("spring", "a Giant Spring", "speed", [.3, 1, 2.5, 5], "{k} Hz", top=1.35, T=4.4)
def _(k):
    n = 1.2 if k is None else k
    N, out = 42, []
    for i in range(N):
        def f(t, i=i):
            h = .36 + .16 * S(TAU * n * t)
            a = i * 30 * math.pi / 180
            return (.32 * C(a), .32 * S(a), .06 + h * i / N), (90, 0, i * 30)
        out.append(P("capsule", (.032, .085), (0, 0, 0), mat="gold", mu=.4, move=f))
    return out + [P("cyl", (.38, .03, .012), (0, 0, 0), mat="steel", mu=.5, move=lambda t: ((0, 0, .11 + .36 + .16 * S(TAU * n * t)), (0, 0, 0)))]


@station("rockbowl", "a Rocking Bowl", "speed", [0, .3, .8, 1.8], "{k} Hz", top=1.5, T=4.8)
def _(k):
    n = .5 if k is None else k
    a = lambda t: 34 * S(TAU * n * t)                                                                               # noqa: E731
    return [P("funnel", (.2, .52, .16, .03), (0, 0, 0), mat="gold", mu=.25, move=lambda t: ((.42 * S(math.radians(a(t))) * .4, 0, .42), (0, a(t), 0))),
            P("cyl", (.21, .03, .01), (0, 0, 0), mat="gold", mu=.25, move=lambda t: ((.168 * S(math.radians(a(t))) - .16 * S(math.radians(a(t))), 0, .42 - .16 * C(math.radians(a(t)))), (0, a(t), 0))),
            P("cone", (.24, .05, .10), (0, 0, .10), mat="black")]


# ---------------------------------------------------------------- tall ones, always alone
@station("hourglass", "an Hourglass", "gap", [.10, .15, .21, .30], "Neck {cm} cm", top=2.05, T=4.8)
def _(k):
    r = (k or .19) + .02
    return [P("funnel", (r, .50, .32, .02), (0, 0, 1.28), mat="glass", mu=.1), P("funnel", (.50, r, .32, .02), (0, 0, .62), mat="glass", mu=.1), P("cyl", (.56, .04, .015), (0, 0, .22), mat="gold", mu=.4),
            P("cyl", (.56, .10, .015), (0, 0, .09), mat="black")]


@station("helix", "a Double Helix", "rpm", [0, 15, 50, 130], "{k} RPM", top=2.0, T=4.8)
def _(k):
    n = 25 if k is None else k

    def e(i):
        def f(t):
            a = math.radians(i * 26 + n * 6 * t)
            z = .18 + .125 * i
            return (.42 * C(a), .42 * S(a), z), (-.42 * C(a), -.42 * S(a), z)
        return f
    return [mbar(e(i), .022) for i in range(12)] + [P("sphere", (.065,), (0, 0, 0), mat="gold" if s else "marble", mu=.3, move=lambda t, i=i, s=s: (e(i)(t)[s], (0, 0, 0))) for i in range(12) for s in (0, 1)]


@station("holetower", "Three Turning Holes", "rpm", [2, 10, 30, 80], "{k} RPM", top=2.05, T=5.0)
def _(k):
    n = 14 if k is None else k

    def m(z, b, s):
        def f(t):
            a = math.radians(b + s * n * 6 * t)
            return (.24 * C(a), .24 * S(a), z), (0, 0, math.degrees(a))
        return f
    return [P("holed", (.5, .5, .03, .012, .26), (0, 0, 0), mat=q, mu=.3, move=m(z, b, s)) for z, b, s, q in ((1.5, 0, 1, "marble"), (1.05, 140, -1, "gold"), (.6, 260, 1, "black"))]


@station("rollstairs", "Rolling Stairs", "rpm", [5, 30, 80, 200], "{k} RPM", top=2.0, T=4.8)
def _(k):
    n = 40 if k is None else k
    return [log(.13, .34, (x, 0, z), "marble" if i % 2 else "steel", rpm=s * n, mu=.7) for i, (x, z, s) in
            enumerate(((-.50, 1.45, 1), (-.22, 1.35, 1), (.06, 1.25, 1), (.50, .90, -1), (.22, .80, -1), (-.06, .70, -1), (-.50, .40, 1), (-.22, .30, 1), (.06, .20, 1)))]
