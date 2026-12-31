"""Experiments with nature and big forces: a magnet over a field of balls, grass, water, lava, steel gears.
They are machines like those of lab_goal.py ("goal:lawn~3@..."); lab_goal loads this file at its end."""
import math

import numpy as np

import lab_goal as LG
import lab_shapes as S
from lab_goal import P, Shot, body, ease, glass_tank, grid, machine, spread, steel, world

WATER = "jelly:water"


def title(words):
    """words with {a} and {b} = the first and the last setting"""
    return lambda L: words.format(a=f"{L[0]:,}", b=f"{L[-1]:,}")


def ramp(x0, z1, r, m, y=.20, n=12):
    """a quarter pipe of slats: from (x0, height z1) down to the ground, to the right. r = radius -> solids, path(s) of a ball on it"""
    A = []
    for i in range(n):
        a0, a1 = (math.radians(90 * j / n) for j in (i, i + 1))
        p, q = [(x0 + r * (1 - math.cos(a)), r * (1 - math.sin(a))) for a in (a0, a1)]
        L, t = math.hypot(q[0] - p[0], q[1] - p[1]), math.atan2(q[1] - p[1], q[0] - p[0])
        nx, nz = math.sin(t), -math.cos(t)
        A.append(P("box", (L / 2 + .012, y, .035, .004), ((p[0] + q[0]) / 2 + nx * .035, 0, (p[1] + q[1]) / 2 + nz * .035 + .072), (0, -math.degrees(t), 0), m, mu=.05))
    return A + [P("box", (.04, y, (r + .07) / 2, .01), (x0 - .075, 0, (r + .07) / 2), mat=m)]


def roll(x0, r, R, far, t0=.12, g=9.8, up=.072):
    """a ball of radius R rolls down the quarter pipe and on along the ground, `far` from its end: t -> (place, turn)"""
    q, dt, a, v, xs, T = r - R, 1 / 240, .10, 0.0, [], 0
    pts = []
    while a < math.pi / 2:                                   # down the curve
        v += g * math.cos(a) * dt * .72
        a += v / q * dt
        pts.append((x0 + r - q * math.cos(a), r - q * math.sin(a) + up))
    x, vx = pts[-1][0], v
    stop = vx * vx / (2 * max(.05, far))                     # slows down evenly and stops there
    while vx > 0:
        vx -= stop * dt
        x += max(0, vx) * dt
        pts.append((x, R + up))
    pts = np.array(pts)
    way = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]

    def move(t):
        i = min(len(pts) - 1, max(0, int((t - t0) / dt)))
        return (float(pts[i][0]), 0, float(pts[i][1])), (0, math.degrees(way[i] / R), 0)
    return move


def grow(w, x, y, z, hx, hy, n, length, stiff=.10, seed=2):
    """a lawn: a fixed board with blades of grass on it -> faces of the board"""
    b = S.block(hx, hy, .035, .01, 12)
    i = w.add_body(b["inside"], b["size"], .05, 0, b["v"], b["n"], (x, y, z + .035), mat="soil")
    B = w.bodies[i]
    w.w[B["a"]:B["b"]] = 0
    g = np.random.default_rng(seed)
    Q = np.c_[g.uniform(-hx + .012, hx - .012, n), g.uniform(-hy + .012, hy - .012, n), np.full(n, .035)]
    N = np.c_[g.normal(0, .16, n), g.normal(0, .16, n), np.ones(n)]
    w.add_hair(i, Q, N / np.linalg.norm(N, axis=1, keepdims=True), length, stiff=stiff)
    w.hair["bend"], w.hair["lay"] = np.zeros((n, 3)), np.c_[g.normal(.05, .010, n), g.normal(0, .012, n), g.normal(-.008, .003, n)]
    return [b["f"]]


def fixed(w, more=None):
    """what grows on a board: the board never moves"""
    B = w.bodies[0]
    a, b, home = B["a"], B["b"], w.x[B["a"]:B["b"]].copy()

    def force(w, t, dt):
        w.v[a:b], w.x[a:b] = 0, home
        if more:
            more(w, t, dt)
    return force


GRASS = dict(hair=dict(r=.0068, mat="hair:grass"), until=2.6)


@machine("magfield", "a Swinging Magnet over 1,000 Steel Balls", "magnet", "magnet", ([10, 50, 100], "Magnet {k}%"), 5, cam=dict(height=2.05, at=(0, 0, .66), tilt=22))
def _(k, V):
    """a magnet on a chain swings over a carpet of steel balls: nothing, a wave, or they all fly to it"""
    L, top, R, per = 1.25, 1.85, .19, 1.9
    a = lambda t: 46 * math.cos(2 * math.pi * t / per) * math.exp(-.28 * t)                                        # noqa: E731
    at = lambda t, d: (d * math.sin(math.radians(a(t))), 0, top - d * math.cos(math.radians(a(t))))                # noqa: E731
    prims = [P("sphere", (R,), (0, 0, 9), mat=V.pick("head", "gold", "copper", "gold"), mu=.9, move=lambda t: (at(t, L), (0, -a(t), 0)))]
    for i in range(12):                                      # the chain: links turned by a quarter
        prims.append(P("ring", (.036, .011), (0, 0, 9), mat="steel", move=lambda t, i=i: (at(t, L - R - .03 - i * .078), (90, -a(t), 0) if i % 2 else (0, 90 - a(t), 0))))
    w = world(V, prims, sub=20, kind="table" if V.q["stand"] in ("square", "round") else None)
    r = .032
    w.add_balls(grid(30, 16, 2, (r,) * 3, .001, 1.13), r, bounce=.1)

    def pull(w, t, dt):
        d = np.array(at(t, L)) - w.x
        q = (d * d).sum(1)
        w.v += d / np.sqrt(q)[:, None] * np.minimum(170.0, .085 * k / (q + .02))[:, None] * dt
        w.v *= 1 - min(.5, 5 * dt) * (q < .12)[:, None]
    return Shot(w, [], dict(balls=dict(r=r, mats=["metal:" + V.colour if V.pick("plain", 0, 1) else "chrome"])), T=3.6, goal=lambda x: float(x[-1][:, 2].mean()), force=pull)


@machine("lawn", "a Field of Real Grass", "grass", "hair", ([1, 20, 200], "{k} kg"), 6, cam=dict(height=1.75, at=(0, 0, .52), tilt=27))
def _(k, V):
    """a ball rolls down a wooden ramp into high grass: the heavier, the deeper it goes"""
    R = {1: .145, 20: .185, 200: .23}[k]
    prims = ramp(-1.22, 0, .80, "wood", .24)
    prims.append(P("sphere", (R,), (0, 0, 9), mat=V.pick("ball", "gold", "chrome", V.colour, "lava"), move=roll(-1.22, .80, R, {1: .34, 20: .86, 200: 1.28}[k])))
    w = world(V, prims, sub=18, kind="table" if V.q["stand"] in ("square", "round") else None)
    f = grow(w, .47, 0, 0, .66, .44, 5200, V.num("high", .22, .32), stiff=.10)
    return Shot(w, f, GRASS, T=3.4, goal=lambda x: float(x[-1][:, 2].mean() * 3), force=fixed(w))


@machine("roller", "a Giant Roller on Fresh Grass", "grass", "hair", ([15, 35, 55], "Grass {k} cm"), 5, cam=dict(height=1.75, at=(0, 0, .50), tilt=22))
def _(k, V):
    """a heavy roller drives over short, long and very long grass"""
    R = V.num("R", .24, .30)
    x = lambda t: -1.12 + 2.24 * ease(t, .15, 2.2)                                                                 # noqa: E731
    z = .07 + R + .015
    prims = [P("cyl", (R, .50, .02), (0, 0, 9), mat=V.stone if V.stone != "wood" else "chrome", mu=.4, move=lambda t: ((x(t), 0, z), (90, math.degrees(x(t) / R), 0))),
             P("cyl", (.04, .60, .008), (0, 0, 9), mat=V.metal, move=lambda t: ((x(t), 0, z), (90, 0, 0)))]
    w = world(V, prims, sub=18, kind="table" if V.q["stand"] in ("square", "round") else None)
    f = grow(w, 0, 0, 0, .76, .46, 5600, k / 100, stiff=.10)
    return Shot(w, f, GRASS, T=3.4, goal=lambda x: float(x[:, :, 2].mean()), force=fixed(w))


@machine("gears", "Two Giant Steel Gears", "squeeze", "soft", LG.SOFT4, 6, cam=dict(height=2.0, at=(0, 0, .70), tilt=12))
def _(k, V):
    """a body falls between two turning gears: they break it, chew it, or pull it through"""
    R, n, z, X, w0 = .27, 12, .74, .395, V.num("turn", 80, 120)
    prims = []
    for s in (-1, 1):
        a = lambda t, s=s: -s * w0 * t + (180 / n if s > 0 else 0)                                                  # noqa: E731
        for y in (-1, 1):
            prims.append(P("cyl", (R * .30, .02, .006), (s * X, y * .215, z), (90, 0, 0), "gold"))
        prims.append(P("cyl", (R, .19, .01), (s * X, 0, z), mat=V.metal, mu=.8, move=lambda t, s=s, a=a: ((s * X, 0, z), (90, a(t), 0))))
        for i in range(n):
            def tooth(t, i=i, s=s, a=a):
                q = math.radians(a(t) + 360 * i / n)
                return (s * X + (R + .028) * math.sin(q), 0, z + (R + .028) * math.cos(q)), (0, math.degrees(q), 0)
            prims.append(P("box", (.036, .19, .042, .008), (s * X, 0, z), mat=V.metal, mu=.9, move=tooth))
        prims.append(P("box", (.045, .03, z / 2, .008), (s * X, .26, z / 2), mat=V.stone))
    prims += [P("cyl", (.46, .035, .012), (0, 0, .035), mat="wood", mu=.5), P("ring", (.46, .030), (0, 0, .085), mat=V.metal, mu=.4)]
    w = world(V, prims, sub=30)
    f = body(V, w, k, (0, 0, z + .66), V.pick("shape", "Ball", "Cube", "Capsule"), .26, pieces=110, breaks=.8)
    return Shot(w, f, T=3.8, goal=LG.below(.45))


@machine("pond", "a Garden Pond", "wave", "liquid", ([40, 120, 260], "{k} Liters"), 5, cam=dict(height=1.95, at=(0, 0, .52), tilt=26))
def _(k, V):
    """a cube of water falls into a pond with a lawn around it: half full, full, or over the edge"""
    h, H, D = .36, .76, .17                                  # hole, outside, depth
    A = [P("box", (H, (H - h) / 2, D, .02), (0, s * (H + h) / 2, D), mat="soil", mu=.5) for s in (-1, 1)] + [P("box", ((H - h) / 2, h, D, .0), (s * (H + h) / 2, 0, D), mat="soil", mu=.5) for s in (-1, 1)]
    A += [P("box", (h + .02, h + .02, .02, .0), (0, 0, .02), mat="soil", mu=.5)]
    A += [P("box", (H + .004, (H - h) / 2 + .004, .022, .01), (0, s * (H + h) / 2, 2 * D + .012), mat="turf", mu=.5) for s in (-1, 1)] + [P("box", ((H - h) / 2 + .004, h, .022, .0), (s * (H + h) / 2, 0, 2 * D + .012), mat="turf", mu=.5) for s in (-1, 1)]
    a = {40: .36, 120: .48, 260: .60}[k]
    shot = LG.pour(V, A, 0, (a, a, a * 1.12), (0, 0, 2 * D + .42 + a / 2), T=3.4, speed=0.0, metal=WATER, goal=lambda x: float((x[-1][:, 2] > .30).mean() * 2))
    g = np.random.default_rng(4)                             # the lawn around the water: it stands still
    q = g.uniform(-H + .01, H - .01, (9000, 2))
    q = q[np.abs(q).max(1) > h + .015]
    d, u = g.normal(0, .035, (len(q), 2)), np.linspace(0, 1, 5)
    L = g.uniform(.07, .12, len(q))
    shot.w.lawn = np.stack([np.stack([q[:, 0] + d[:, 0] * t * t, q[:, 1] + d[:, 1] * t * t, 2 * D + .03 + L * t], 1) for t in u], 1)
    return shot


@machine("splash", "a Pool of Clear Water", "wave", "liquid", ([5, 50, 500], "{k} kg"), 5, cam=dict(height=1.8, at=(0, 0, .56), tilt=16))
def _(k, V):
    """a stone ball falls into a glass pool: a ring, a crown, or nothing stays inside"""
    r, v = {5: .10, 50: .18, 500: .28}[k], {5: .7, 50: .9, 500: 1.0}[k]
    t0, z0 = .55, 1.75

    def fall(t):
        z = z0 - 4.9 * max(0, t - t0) ** 2
        if z < .47 + r:                                      # the water slows it down
            tw = t0 + math.sqrt((z0 - .47 - r) / 4.9)
            z = r + .012 + .458 * math.exp(-(t - tw) * 10.0 * v)
        return (.0, 0, max(r + .01, z)), (0, 40 * t, 0)
    prims = glass_tank(.44, .34, .55) + [P("sphere", (r,), (0, 0, 9), mat=V.pick("ball", V.stone if V.stone != "wood" else "gold", "gold", "chrome"), mu=.2, move=fall)]
    return LG.pour(V, prims, 0, (.84, .64, .49), (0, 0, .26), T=3.4, speed=0.0, metal=WATER, goal=lambda x: float(x[:, :, 2].max(0).mean() * 2))


@machine("lavaflow", "a City of Glass Towers", "wave", "liquid", ([95, 60, 10], "Thickness {k}%"), 5, cam=dict(height=1.9, at=(0, 0, .56), tilt=24))
def _(k, V):
    """glowing lava comes down a stone ramp between towers"""
    prims = ramp(-1.10, 0, .74, V.stone if V.stone != "wood" else "granite", .30)
    g = np.random.default_rng(int(V.num("city", 0, 99)))
    prims += [P("box", (.075, .075, hh / 2, .01), (x, y, .072 + hh / 2), mat=V.pick("tower", V.metal, "marble", "chrome"), mu=.3) for x in (.02, .32, .62) for y in (-.22, .0, .22) for hh in [g.uniform(.16, .52)]]
    prims += [P("box", (.66, .40, .036, .01), (.32, 0, .036), mat="granite" if V.stone == "marble" else "marble", mu=.4)]
    prims += [P("box", (1.05, .012, .30, .004), (-.06, s * .42, .30), mat="glass", mu=.1) for s in (-1, 1)] + [P("box", (.012, .42, .14, .004), (.98, 0, .14), mat="glass", mu=.1)]
    return LG.pour(V, prims, k, (.26, .50, .62), (-.92, 0, 1.22), T=3.8, speed=0.0, metal="lava", kind="table" if V.q["stand"] != "floor" else None, goal=lambda x: float(x[-1][:, 0].mean()))


@machine("meteor", "a Tower of 500 Cubes", "launch", "speed", ([3, 7, 14], "{k} m/s"), 5, cam=dict(height=1.95, at=(0, 0, .62), tilt=16))
def _(k, V):
    """a glowing meteor comes in from above and hits a tower"""
    w = world(V, [], sub=30, kind="floor" if V.q["stand"] == "floor" else "table")
    h = .044
    n = V.pick("tower", (5, 5, 16), (6, 5, 13), (4, 6, 17))
    w.add_many((h,) * 3, grid(*n, (h,) * 3, 0) + (.22, 0, 0), weight=.05, mats=[V.colour, V.pick("second", "marble", "gold", V.colour)])
    f = steel(w, .15, (-1.15, 0, 1.50), 3.5, "lava")
    b = w.bodies[-1]
    q = np.array([1.37, 0, -.85]) / math.hypot(1.37, .85)

    def fly(w, t, dt):
        c = w.x[b["a"]:b["b"]].mean(0)
        if t <= .35:
            w.v[b["a"]:b["b"]] = 0
        elif c[0] < -.20:
            w.v[b["a"]:b["b"]] = q * k
    return Shot(w, f, T=3.0, goal=spread, force=fly)


NAMES = dict(magfield="{a}% to {b}% Magnet Power: A Swinging Magnet vs 1,000 Steel Balls", lawn="{a} kg to {b} kg: Heavy Ball vs Real Grass", roller="Short to Long: A Giant Roller vs Fresh Grass",
             gears="Glass to Jelly: Two Giant Steel Gears", pond="{a} to {b} Liters: Water vs a Garden Pond", splash="{a} kg to {b} kg: Stone Ball vs a Pool of Clear Water",
             lavaflow="Thick to Thin: Lava vs a City of Towers", meteor="{a} m/s to {b} m/s: A Meteor vs a Tower of Cubes")
for _n, _t in NAMES.items():
    LG.ALL[_n]["title"] = title(_t)
