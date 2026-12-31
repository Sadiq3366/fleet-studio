"""Experiments with a goal: every machine asks one question (does it fit, does it hold, how far does it fly?) and every round
gives another answer.  key = "goal:MACHINE~VARIANT@colour,look,light,stand,rN,xS"

A machine is a function(k, V) -> Shot (world, faces, picture facts, seconds, goal). k = the setting of this round, V = the
variant: shape, sizes and materials, all drawn from VARIANT, so the same variant is always the same experiment.
  python lab_goal.py sketch OUT.jpg KEY ...      a quick look without Blender (dots), all rounds
"""
import math
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.dirname(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import lab_fluid as U  # noqa: E402
import lab_hero as LH  # noqa: E402
import lab_shapes as S  # noqa: E402
from lab_sim import World, prim as P  # noqa: E402

COLOURS = ["red", "blue", "green", "purple", "teal", "orange", "pink", "yellow"]
LIGHTS = ["soft", "side", "warm", "cool", "spot"]
STONES = ["marble", "granite", "black", "jade", "rosso", "azure", "honey", "wood"]
METALS = ["gold", "chrome", "steel", "copper", "rosegold", "ink", "white"]
STANDS = ["square", "round", "table", "drum", "floor"]
SOFT4 = ([0, 30, 65, 100], "Softness {k}%")
SOFT = ([0, 25, 50, 75, 100], "Softness {k}%")
THICK = ([0, 30, 60, 90], "Thickness {k}%")
ALL = {}


class Variant:
    """the free choices of one experiment. pick(name, ...) is stable: the same variant always answers the same"""

    def __init__(self, machine, n, q):
        self.seed, self.q = f"{machine}~{n}", q
        self.colour, self.slow = q["colour"], q["slow"]

    def pick(self, name, *options):
        return random.Random(f"{self.seed}/{name}").choice(options)

    def num(self, name, a, b):
        return random.Random(f"{self.seed}/{name}").uniform(a, b)

    @property
    def stone(self):
        return self.q["stone"] or self.pick("stone", "marble", "granite", "marble", "black")

    @property
    def metal(self):
        return self.q["metal"] or self.pick("metal", "gold", "chrome", "steel")


class Shot:
    def __init__(self, world, faces=(), pic=None, T=3.6, goal=None, fluid=None, force=None, cam=None, stand=True):
        self.w, self.faces, self.pic, self.T, self.goal, self.fluid, self.force = world, list(faces), pic or {}, T, goal, fluid, force
        self.cam, self.stand = cam or {}, stand


def machine(name, words, group, kind, setting, variants=3, n=None, cam=None):
    """name: what is asked, words: for titles, group: never two of one group in a row, setting: (levels, label)"""
    def put(fn):
        ALL[name] = dict(fn=fn, words=words, group=group, kind=kind, levels=setting[0], label=setting[1], variants=variants, cam=cam or {})
        return fn
    return put


def stand(kind, stone, hole=0.0):
    """what the machine stands on. hole = a pit in the middle"""
    if hole:
        return [P("holed", (.80, .80, 1.0, .05, hole), (0, 0, -1.0), (0, 0, 45), stone)]
    base = stone if stone == "wood" else "marble" if stone == "granite" else "granite"     # a plate on a block of the other stone
    return {"square": [P("box", (.78, .78, .06, .025), (0, 0, -.06), (0, 0, 45), stone), P("box", (.73, .73, 1.0, .04), (0, 0, -1.12), (0, 0, 45), base)],
            "round": [P("cyl", (.95, .06, .025), (0, 0, -.06), mat=stone), P("cyl", (.89, 1.0, .04), (0, 0, -1.12), mat=base)],
            "table": [P("box", (1.45, .62, .09, .04), (0, 0, -.09), mat=stone), P("cyl", (.12, .9, .02), (0, 0, -1.08), mat="steel")],
            "drum": [P("cyl", (.98, .16, .05), (0, 0, -.16), mat=stone), P("cyl", (.80, .05, .01), (0, 0, -.36), mat="gold"), P("cyl", (.98, .8, .05), (0, 0, -1.21), mat=base)],
            "floor": [P("box", (40, 40, .10, .0), (0, 20, -.10), mat="floor", mu=.5)]}[kind]


def world(V, prims, hole=0.0, sub=22, kind=None):
    w = World(list(prims) + stand(kind or V.q["stand"], V.stone, hole), fps=30 * V.slow, sub=max(12, round(sub / V.slow)))
    return w


def body(V, w, k, pos, shape=None, r=.30, rot=(0, 0, 0), clear=None, weight=1.0, breaks=2.0, pieces=90, fine=1.0):
    """the main character, from glass (0) to jelly (100) -> faces"""
    shape = shape or V.pick("shape", "Ball", "Cube", "Ring", "Capsule")
    b, sp = form(shape, r)
    k = k and round(6 + .66 * k)                             # 100% is still a jelly that holds together, not a rag
    c = ("jelly:" if shape != "Star" and (V.pick("clear", True, True, False) if clear is None else clear) else "") + V.colour
    return LH.soft_or_glass(w, b, sp * fine, k, pos, c, rot=rot, weight=weight, breaks=breaks, pieces=pieces)


def form(name, r):
    if name == "Cube":
        return S.block(r * .84, r * .84, r * .84, .04, 16), r / 5.6
    if name == "Ring":
        return S.ring(r * .92, r * .37), r * .136
    if name == "Capsule":
        return S.capsule(r * .62, r * .60, 34), r / 6.6
    if name == "Star":
        return S.star(r * 1.12, r * .42), r / 6.4
    return S.ball(r, 44), r / 6.0


def steel(w, r, pos, weight=6.0, mat="chrome"):
    o = S.ball(r, 40)
    w.add_body(o["inside"], o["size"], r / 3.6, 0, o["v"], o["n"], pos, weight=weight, mat=mat)
    return [o["f"]]


def ease(t, a, b):
    """0 before a, 1 after b, smooth between"""
    q = min(1.0, max(0.0, (t - a) / (b - a)))
    return q * q * (3 - 2 * q)


def posts(R, z, n=4, r=.03, mat="chrome", a0=45):
    return [P("cyl", (r, z / 2, .004), (R * math.cos(math.radians(a0 + i * 360 / n)), R * math.sin(math.radians(a0 + i * 360 / n)), z / 2), mat=mat) for i in range(n)]


def glass_tube(r, z0, z1, wall=.012, mat="glass"):
    return P("funnel", (r, r, (z1 - z0) / 2, wall), (0, 0, (z0 + z1) / 2), mat=mat, mu=.12)


def glass_tank(hx, hy, h, wall=.02, z=0.0):
    return [P("box", (hx + 2 * wall, wall, h / 2, .006), (0, s * (hy + wall), z + h / 2), mat="glass", mu=.12) for s in (-1, 1)] + \
           [P("box", (wall, hy, h / 2, .006), (s * (hx + wall), 0, z + h / 2), mat="glass", mu=.12) for s in (-1, 1)]


def below(z):
    """goal: which part of everything ends below z"""
    return lambda x: float((x[-1][:, 2] < z).mean())


def inside(r, z0, z1):
    return lambda x: float(((np.hypot(x[-1][:, 0], x[-1][:, 1]) < r) & (x[-1][:, 2] > z0) & (x[-1][:, 2] < z1)).mean())


def spread(x):
    return float(np.clip(np.std(x[-1][:, 0]) + np.std(x[-1][:, 2]), 0, 3))


def grid(nx, ny, nz, d, z0, gap=1.01):
    a = [(np.arange(n) - (n - 1) / 2) * 2 * h * gap for n, h in zip((nx, ny), d)]
    z = z0 + d[2] + np.arange(nz) * 2 * d[2] * gap
    return np.stack(np.meshgrid(a[0], a[1], z, indexing="ij"), -1).reshape(-1, 3)


# ------------------------------------------------------------------ squeeze and press
@machine("keyhole", "a Hole That Is Too Small", "squeeze", "soft", SOFT4, 6, cam=dict(height=1.95, at=(0, 0, .66)))
def _(k, V):
    """a steel plunger pushes the body through a hole that is smaller than the body"""
    R, h = V.num("hole", .258, .270), .74
    down = lambda t: ((0, 0, 1.85 - 1.22 * ease(t, .35, 1.7)), (0, 0, 0))                                            # noqa: E731  it stays down: going up it would pull the body out again
    top = V.pick("top", "box", "cyl")
    plate = P("holed", (.55, .55, .05, .02, R), (0, 0, h), (0, 0, 0), V.stone, mu=.02)
    w = world(V, [plate, P("ring", (R + .012, .018), (0, 0, h + .05), mat="gold", mu=.02), P("cyl", (R * .92, .06, .02), (0, 0, 9), mat=V.metal, move=down),
                  P("cyl", (.035, .9, .005), (0, 0, 9), mat="steel", move=lambda t: ((0, 0, down(t)[0][2] + .95), (0, 0, 0)))]
              + posts(.68, h - .04, 4, .028, V.metal, 45), sub=26)               # a leg in every corner, the view in front is free
    s = "Ball"                                               # corners were pushed through the plate
    f = body(V, w, k, (0, 0, h + .05 + .34), s, V.num("r", .285, .305), pieces=110, breaks=1.0)
    return Shot(w, f, T=3.6, goal=below(h - .12))


@machine("walls", "Two Closing Walls", "squeeze", "soft", SOFT4, 6)
def _(k, V):
    """two stone walls close, wait, and open again: it bursts, bends, or becomes a flat cake"""
    gap = V.num("gap", .11, .15)
    x = lambda t: .95 - (.95 - gap) * ease(t, .25, 1.25) + (.75 - gap) * ease(t, 1.75, 2.35)                       # noqa: E731
    side = V.pick("side", "box", "cyl")
    size = (.10, .42, .40, .03) if side == "box" else (.42, .10, .03)
    prims = [P(side, size, (9, 0, 0), mat=V.stone, mu=.5, move=(lambda t, s=s: ((s * (x(t) + .10), 0, .43), (0, 0, 0) if side == "box" else (0, 90, 0)))) for s in (-1, 1)]
    prims += [P("cyl", (.04, .7, .005), (9, 0, 0), mat=V.metal, move=(lambda t, s=s: ((s * (x(t) + .90), 0, .43), (0, 90, 0)))) for s in (-1, 1)]
    w = world(V, prims, sub=26, kind="table" if V.q["stand"] in ("square", "round") else None)
    s = V.pick("shape", "Ball", "Capsule", "Star", "Ring")
    f = body(V, w, k, (0, 0, .47 if s == "Capsule" else .36), s, .32, (90, 0, 0) if s in ("Star", "Ring") else (0, 0, 0), pieces=110, breaks=.7)
    return Shot(w, f, T=3.3, goal=spread)


# ------------------------------------------------------------------ break, hold, sink
@machine("floors", "Five Glass Floors", "break", "weight", ([1, 5, 20, 100], "{k} kg"), 5, cam=dict(height=2.5, at=(0, 0, .86)))
def _(k, V):
    """a steel ball falls on glass floors, one above the other: how many does it break?"""
    n, r = 5, {1: .10, 5: .13, 20: .17, 100: .22}[k]
    dz = V.num("dz", .28, .32)
    prims = [P("box", (.035, .38, .025, .006), (s * .38, 0, .20 + i * dz), mat=V.metal) for i in range(n) for s in (-1, 1)]
    prims += [P("box", (.03, .03, (.2 + n * dz) / 2, .006), (s * .44, y * .34, (.2 + n * dz) / 2), mat="steel") for s in (-1, 1) for y in (-1, 1)]
    w = world(V, prims, sub=24)
    f, b = [], S.block(.40, .36, .050, .008, 10)
    for i in range(n):
        f += LH.soft_or_glass(w, b, .0325, 0, (0, 0, .20 + .025 + .052 + i * dz), "jelly:" + V.colour, breaks=2.2, pieces=46, weight=1.1)
    top = .2 + n * dz
    f += steel(w, r, (.01, .01, top + .75), {1: .45, 5: 1.8, 20: 7, 100: 30}[k])
    return Shot(w, f, T=3.0, goal=lambda x: float(x[-1][-60:, 2].mean()))


@machine("net", "a Soft Net", "hold", "weight", ([1, 10, 50, 300], "{k} kg"), 4, cam=dict(height=2.1, at=(0, 0, .74)))
def _(k, V):
    """a stretched soft sheet: a heavier and heavier ball falls on it"""
    h, R = .95, .62
    prims = [P("box", (.70, .045, .045, .015), (0, s * .62, h), mat=V.stone) for s in (-1, 1)] + [P("box", (.041, .61, .041, .012), (s * .62, 0, h), mat=V.stone) for s in (-1, 1)]
    w = world(V, prims + [q for q in posts(.88, h - .04, 4, .032, V.metal)], sub=26)
    sp = .05
    b = S.block(.60, .60, .042, .02, 26)
    i = w.add_body(b["inside"], b["size"], sp, 42, b["v"], b["n"], (0, 0, h), weight=.4, mat=("jelly:" if V.pick("clear", 0, 1) else "") + V.colour, hold=0)
    B = w.bodies[i]
    e = np.abs(w.x[B["a"]:B["b"], :2]).max(1) > R - .11
    pins = B["a"] + np.nonzero(e)[0]
    w.w[pins], home = 0, w.x[pins].copy()

    def hold(w, t, dt):
        w.v[pins], w.x[pins] = 0, home
    r = {1: .10, 10: .14, 50: .19, 300: .25}[k]
    f = [b["f"]] + steel(w, r, (.02, .01, h + .62 + r), {1: .05, 10: .35, 50: 1.6, 300: 9}[k], V.pick("ball", "chrome", "gold"))
    return Shot(w, f, T=3.2, goal=lambda x: float(x[:, -60:, 2].mean(1).min()), force=hold)


@machine("pool", "a Pool of 1,500 Pearls", "sink", "weight", ([1, 10, 50, 300], "{k} kg"), 4)
def _(k, V):
    """a ball falls into a glass box full of small balls: it lies on top, or it goes down to the bottom"""
    round_, r = V.pick("tank", 0, 1), .042
    w = world(V, [glass_tube(.50, 0, .72)] if round_ else glass_tank(.46, .46, .72), sub=20)
    g = np.arange(-.42, .43, 2.06 * r)
    q = np.stack(np.meshgrid(g, g, r + np.arange(7) * 1.86 * r, indexing="ij"), -1).reshape(-1, 3)
    q[:, :2] += ((np.round(q[:, 2] / (1.86 * r)) % 2) * .6 * r)[:, None]
    q = q[(np.hypot(q[:, 0], q[:, 1]) < .45) if round_ else (np.abs(q[:, :2]) < .43).all(1)]
    w.add_balls(q, r, bounce=.15)
    R = {1: .15, 10: .17, 50: .19, 300: .22}[k]
    f = steel(w, R, (.02, .01, 1.45), {1: .06, 10: .6, 50: 6, 300: 40}[k], V.pick("ball", "gold", "chrome"))
    return Shot(w, f, dict(balls=dict(r=r, mats=["metal:" + V.colour])), T=3.0, goal=lambda x: float(x[-1][-60:, 2].mean()))


# ------------------------------------------------------------------ launch, stack, chain
@machine("yank", "the Tablecloth Trick", "stack", "speed", ([.5, 1.5, 4, 12], "{k} m/s"), 4)
def _(k, V):
    """the plate under a tower is pulled away, slowly or very fast: does the tower stay?"""
    a = .35
    def x(t):
        return 0.0 if t < a else min(2.6, k * (t - a) if k > 2 else k * (t - a))
    prims = [P("box", (.46, .40, .022, .006), (0, 0, .024), mat=V.metal, mu=.30, move=lambda t: ((x(t), 0, .024), (0, 0, 0))),
             P("cyl", (.022, .5, .004), (9, 0, 0), mat="steel", move=lambda t: ((x(t) + .95, 0, .024), (0, 90, 0)))]
    w = world(V, prims, sub=24, kind="table" if V.q["stand"] in ("square", "round") else None)
    n = V.pick("floors", 6, 7, 8)
    if V.pick("tower", 0, 1):                                # bricks, every floor turned by a quarter
        half, q, R = (.24, .078, .06), [], []
        for i in range(n):
            for j in (-1, 0, 1):
                q.append((0, j * .16, .05 + .06 + i * .1215) if i % 2 == 0 else (j * .16, 0, .05 + .06 + i * .1215))
                R.append((0, 0, 0) if i % 2 == 0 else (0, 0, 90))
        w.add_many(half, q, R, weight=.5, mats=[V.colour, "marble"])
    else:
        w.add_many((.085,) * 3, grid(2, 2, n, (.085,) * 3, .049), weight=.3, mats=[V.colour, "gold"])
    return Shot(w, [], T=3.0, goal=lambda x: float(x[-1][:, 2].max()))


@machine("cannon", "a Wall of 600 Cubes", "launch", "speed", ([3, 6, 10, 16], "{k} m/s"), 5, cam=dict(height=1.62, at=(-.08, 0, .52)))
def _(k, V):
    """a steel ball is shot at a wall"""
    z = V.num("aim", .38, .55)
    prims = [P("funnel", (.17, .17, .30, .035), (-1.12, 0, z), (0, 90, 0), V.stone, mu=.05), P("box", (.22, .16, z / 2 - .1, .03), (-1.12, 0, z / 2 - .1), mat=V.metal)]
    w = world(V, prims, sub=30, kind="floor" if V.q["stand"] == "floor" else "table")
    h = .042
    nx, ny, nz = V.pick("wall", (2, 10, 14), (3, 9, 12), (3, 8, 15))
    if V.pick("form", 0, 1):
        q = np.vstack([grid(nx, max(1, ny - i), 1, (h,) * 3, i * 2 * h * 1.01) for i in range(ny)] + [grid(nx, ny, 0, (h,) * 3, 0)])
    else:
        q = grid(nx, ny, nz, (h,) * 3, 0)
    w.add_many((h,) * 3, q + (.42, 0, 0), weight=.05, mats=[V.colour, "gold"] if V.pick("two", 0, 1) else [V.colour])
    f = steel(w, .13, (-1.07, 0, z), 3.2)
    b = w.bodies[-1]

    def shoot(w, t, dt):
        if t <= .30:
            w.v[b["a"]:b["b"]] = 0
            if t + dt > .30:
                w.v[b["a"]:b["b"]] = (k, 0, 0 if k > 5 else 1.0)
    return Shot(w, f, T=3.0, goal=spread, force=shoot)


@machine("domino", "a Growing Domino Line", "chain", "chain", ([40, 25, 12, 4], "Gap {k} cm"), 4, cam=dict(height=1.6, at=(0, 0, .34)))
def _(k, V):
    """every domino is bigger than the one before. With a big gap the line stops"""
    prims = []
    n, q, R, sizes, x = 11, [], [], [], -1.25
    w = world(V, prims, sub=26, kind="floor" if V.q["stand"] == "floor" else "table")
    half = (.022, .10, .19)
    n = min(26, int(2.3 / (2 * half[0] + k / 100)) + 1)
    arc = V.pick("way", 0, 1)
    for i in range(n):
        x = -1.15 + i * (2 * half[0] + k / 100)
        q.append((x, .22 * math.sin(x * 2.2) if arc else 0, half[2] + .002))
        R.append((0, 0, math.degrees(math.atan(.22 * 2.2 * math.cos(x * 2.2))) if arc else 0))
    w.add_many(half, q, R, weight=.35, mats=[V.colour, "marble"] if V.pick("two", 0, 1) else [V.colour])
    f = steel(w, .07, (-1.33, q[0][1], .30), .6, "gold")
    b = w.bodies[-1]

    def push(w, t, dt):
        if t < .10:
            w.v[b["a"]:b["b"]] = (1.8, 0, .2)
    return Shot(w, f, T=4.0, goal=lambda x: float((x[-1][:n, 2] < half[2] * .8).mean()), force=push)


@machine("jump", "a Marble Ski Jump", "launch", "height", ([.4, .6, .9], "Start {k} m"), 4, cam=dict(height=2.25, at=(-.25, 0, .72)))
def _(k, V):
    """a ball rolls down a ramp and jumps: too short, into the glass, too far"""
    pts, a = [], np.linspace(0, 1, 13)
    for t in a:                                              # a curve down with a small lip at the end
        pts.append((-1.62 + 1.25 * t, .46 + 1.25 * (1 - t) ** 2.0 + .10 * max(0, t - .72) ** 1.0))
    prims = []
    for (x0, z0), (x1, z1) in zip(pts, pts[1:]):
        L, ang = math.hypot(x1 - x0, z1 - z0), math.degrees(math.atan2(z1 - z0, x1 - x0))
        for y, hy, up in ((0, .13, 0), (-.14, .018, .05), (.14, .018, .05)):
            nx, nz = -math.sin(math.radians(ang)), math.cos(math.radians(ang))
            prims.append(P("box", (L / 2 + .012, hy, .022 + up, .004), ((x0 + x1) / 2 + nx * (up - .022), y, (z0 + z1) / 2 + nz * (up - .022)), (0, -ang, 0), V.stone if not up else V.metal, mu=.03))
    prims += [P("cyl", (.03, z / 2, .004), (x, 0, z / 2 - .03), mat="steel") for x, z in (pts[2], pts[6], pts[11])]
    cup = .48
    prims += [P("funnel", (.13, .21, .17, .014), (cup, 0, .185), mat="glass", mu=.2)]
    w = world(V, prims, sub=26, kind="floor" if V.q["stand"] == "floor" else "table")
    i = min(range(13), key=lambda i: abs(pts[i][1] - .46 - k))
    s = .5 if V.pick("ball", 0, 1) else 0
    b = S.ball(.095, 36)
    if s:
        w.add_body(b["inside"], b["size"], .026, 0, b["v"], b["n"], (pts[i][0] + .04, 0, pts[i][1] + .13), weight=1.2, mat="chrome", bounce=.35)
    else:
        w.add_body(b["inside"], b["size"], .022, 14, b["v"], b["n"], (pts[i][0] + .04, 0, pts[i][1] + .13), weight=1.0, mat=V.colour, bounce=.45)
    return Shot(w, [b["f"]], T=3.6, goal=lambda x: float(x[-1][:, 0].mean()))


# ------------------------------------------------------------------ fill, flow, spin
@machine("vase", "a Glass Vase", "fill", "balls", ([50, 400, 1500, 3000], "{k:,} Balls"), 4)
def _(k, V):
    """balls rain into a glass: a few, half full, over the edge"""
    r = .036
    a, b = V.pick("form", (.24, .42), (.40, .28), (.33, .33))
    w = world(V, [P("funnel", (a, b, .42, .014), (0, 0, .45), mat="glass", mu=.15), P("cyl", (a + .03, .012, .004), (0, 0, .014), mat=V.metal)], sub=18)
    rng = np.random.default_rng(4)
    per, z = 26, 1.15 + np.arange(k) // 26 * (2.05 * r)
    ang, rad = (np.arange(k) % per) * 2.399, .19 * np.sqrt(((np.arange(k) % per) + .5) / per)
    q = np.stack([rad * np.cos(ang + z), rad * np.sin(ang + z), z], 1) + rng.normal(0, .002, (k, 3))
    w.add_balls(q, r, bounce=.25)
    fast = V.pick("rain", 2.6, 3.4)

    def pour(w, t, dt):                                      # a steady stream instead of one long fall
        up = w.x[:, 2] > 1.12
        w.v[up] = (0, 0, -fast)
    return Shot(w, [], dict(balls=dict(r=r, mats=["metal:" + V.colour])), T=4.4, goal=lambda x: float((np.hypot(x[-1][:, 0], x[-1][:, 1]) > .5).sum()), force=pour)


@machine("cubefall", "a Box That Is Too Small", "fill", "cubes", ([1, 27, 343, 2744], "{k:,} Cubes"), 4)
def _(k, V):
    """the same big cube, cut into more and more small ones, falls over a marble ball into a glass box"""
    m, H = round(k ** (1 / 3)), .27
    h = H / m
    what = V.pick("under", "sphere", "cone", "steps")
    under = {"sphere": [P("sphere", (.17,), (0, 0, .16), mat=V.stone)], "cone": [P("cone", (.26, .02, .20), (0, 0, .20), mat=V.metal)],
             "steps": [P("box", (.24, .24, .05, .01), (0, 0, .05), mat=V.stone), P("box", (.12, .12, .05, .01), (0, 0, .15), mat=V.metal)]}[what]
    w = world(V, glass_tank(.34, .34, .62) + under, sub=22)
    q = grid(m, m, m, (h,) * 3, 1.05)
    w.add_many((h,) * 3, q, np.tile((0, 0, 0 if m > 1 else 45), (k, 1)), weight=6.0 / k, mats=[V.colour if V.colour != "yellow" else "gold"] + (["gold"] if V.pick("two", 0, 1) else []))
    return Shot(w, [], T=3.2, goal=inside(.5, 0, .62))


@machine("hourglass", "a Glass Hourglass", "flow", "size", ([120, 80, 50, 28], "Balls {k} mm"), 4, cam=dict(height=2.05, at=(0, 0, .74)))
def _(k, V):
    """balls run through the narrow middle, until they are too big"""
    r, neck = k / 2000, V.num("neck", .125, .14)
    w = world(V, [P("funnel", (neck, .46, .30, .014), (0, 0, 1.12), mat="glass", mu=.12), P("funnel", (.46, neck, .30, .014), (0, 0, .50), mat="glass", mu=.12),
                  P("ring", (neck + .025, .022), (0, 0, .81), mat=V.metal), P("cyl", (.50, .03, .01), (0, 0, .17), mat=V.stone), P("ring", (.475, .028), (0, 0, 1.42), mat=V.metal)] + posts(.475, 1.42, 3, .02, V.metal, 90), sub=20)
    n = max(24, min(900, int(.036 / (r ** 3 * 8))))
    q, z = [], 1.10
    while len(q) < n:
        R = min(.36, max(.05, neck + (z - .82) * .53 - r - .03))
        g = np.arange(-R, R + 1e-6, 2.08 * r)
        G = np.array([(x, y, z) for x in g for y in g if math.hypot(x, y) <= R]) if len(g) else np.array([(0, 0, z)])
        q += list(G)
        z += 2.02 * r
    w.add_balls(np.array(q[:n]) + np.random.default_rng(2).normal(0, .001, (n, 3)), r, bounce=.2)
    return Shot(w, [], dict(balls=dict(r=r, mats=["metal:" + V.colour])), T=4.2, goal=below(.80))


@machine("centrifuge", "a Spinning Bowl", "spin", "speed", ([60, 110, 160, 320], "{k} RPM"), 5)
def _(k, V):
    """a bowl with balls turns faster and faster: they climb the wall and fly out"""
    n, r, top = 420, .040, V.num("top", .62, .72)
    a = lambda t: k * 6 * (t * min(1, t / 1.6) / (2 if t < 1.6 else 1) - (.8 if t >= 1.6 else 0))                   # noqa: E731
    spin = lambda z, phase=0, R=0.0: (lambda t: ((R * math.cos(math.radians(a(t) + phase)), R * math.sin(math.radians(a(t) + phase)), z), (0, 0, a(t) + phase)))   # noqa: E731
    prims = [P("funnel", (.26, top, .26, .02), (0, 0, .42), mat=V.pick("bowl", "glass", V.stone), mu=.9, move=spin(.42)), P("cyl", (.28, .03, .01), (0, 0, .15), mat=V.metal, mu=.9, move=spin(.15)),
             P("cyl", (.06, .07, .005), (0, 0, .06), mat="steel")]
    prims += [P("box", (.20, .012, .035, .004), (0, 0, .2), mat=V.metal, mu=.6, move=spin(.215, i * 120, .0)) for i in range(3)]
    w = world(V, prims, sub=24)
    q = [(x, y, .305 + i * .083) for i in range(9) for x in np.arange(-.415, .42, .083) for y in np.arange(-.415, .42, .083) if math.hypot(x, y) < .20 + i * .045]
    w.add_balls(np.array(q[:n]), r, bounce=.2)
    return Shot(w, [], dict(balls=dict(r=r, mats=["metal:" + V.colour])), T=3.8, goal=lambda x: float((np.hypot(x[-1][:, 0], x[-1][:, 1]) > .8).mean()))


@machine("tube", "a Glass Tube", "stack", "soft", ([1, 3, 5, 8], "{k} Jellies"), 3, cam=dict(height=2.1, at=(0, 0, .72)))
def _(k, V):
    """jelly cubes fall into a tube, one on the other: the lower ones are pressed flat"""
    w = world(V, [glass_tube(.27, 0, 1.35, .014), P("ring", (.27, .022), (0, 0, 1.35), mat=V.metal), P("ring", (.27, .022), (0, 0, .02), mat=V.metal)], sub=24)
    f = []
    s = V.pick("shape", "Cube", "Ball")
    b, sp = form(s, .20)
    for i in range(k):
        w.add_body(b["inside"], b["size"], sp * 1.15, 52, b["v"], b["n"], (.01, .0, 1.65 + i * .52), (8 * i, 5, 30 * i), mat="jelly:" + (V.colour if i % 2 == 0 or V.pick("one", 0, 1) else "yellow"))
        f.append(b["f"])
    return Shot(w, f, T=4.2, goal=lambda x: float(x[-1][:, 2].max()))


# ------------------------------------------------------------------ magnet and brush
@machine("duel", "Two Magnets Fighting", "magnet", "magnet", ([0, 35, 65, 100], "Right Magnet {k}%"), 4)
def _(k, V):
    """two steel balls pull at the same heap of small balls: the right one gets stronger"""
    z, X = V.num("z", .62, .75), .74
    q = V.pick("head", "sphere", "box")
    prims = [P(q, (.17,) if q == "sphere" else (.15, .15, .15, .03), (s * X, 0, z), mat="chrome" if s > 0 else "gold", mu=.9) for s in (-1, 1)]
    prims += [P("cyl", (.03, z / 2 - .06, .004), (s * X, 0, z / 2 - .06), mat="steel") for s in (-1, 1)]
    w = world(V, prims, sub=20, kind="table" if V.q["stand"] in ("square", "round") else None)
    r = .036
    w.add_balls(grid(9, 9, 7, (r,) * 3, .001, 1.012), r, bounce=.1)
    A = [(np.array([s * X, 0, z]), f) for s, f in ((-1, 45), (1, k))]

    def pull(w, t, dt):
        if t < .35:
            return
        for c, f in A:
            d = c - w.x
            q = (d * d).sum(1)
            w.v += d / np.sqrt(q)[:, None] * np.minimum(170.0, .19 * f / (q + .03))[:, None] * dt
            w.v *= 1 - min(.5, 5 * dt) * (q < .13)[:, None]
    return Shot(w, [], dict(balls=dict(r=r, mats=["metal:" + V.colour])), T=1.9, goal=lambda x: float(x[-1][:, 0].mean()), force=pull)


@machine("brushwalls", "Two Closing Walls", "brush", "hair", ([30, 300, 3000], "{k:,} Brushes"), 4)
def _(k, V):
    """a brush ball between two walls: hairs bend and open again like a flower"""
    x = lambda t: .95 - .70 * ease(t, .25, 1.2) + .62 * ease(t, 1.7, 2.3)                                         # noqa: E731
    prims = [P("box", (.08, .45, .45, .02), (9, 0, 0), mat="glass" if s > 0 and V.pick("see", 0, 1) else V.stone, move=(lambda t, s=s: ((s * (x(t) + .08), 0, .48), (0, 0, 0)))) for s in (-1, 1)]
    prims += [P("cyl", (.04, .7, .005), (9, 0, 0), mat=V.metal, move=(lambda t, s=s: ((s * (x(t) + .86), 0, .48), (0, 90, 0)))) for s in (-1, 1)]
    w = world(V, prims + [P("cyl", (.05, .11, .005), (0, 0, .11), mat=V.metal), P("ring", (.13, .025), (0, 0, .235), mat="gold", mu=1.2)], sub=20)
    return hairball(V, w, k, (0, 0, .50), .28, 3.0)


def hairball(V, w, n, pos, length, T):
    cap = V.pick("core", 0, 1)
    b = S.capsule(.15, .13, 34) if cap else S.ball(.20, 40)
    i = w.add_body(b["inside"], b["size"], .055 if cap else .065, 0, b["v"], b["n"], pos, mat=V.pick("skin", V.colour, "gold", "chrome"))
    Q, N = S.spots(b, n)
    w.add_hair(i, Q, N, length, stiff=.11, back=.016 * min(1, (500 / max(1, len(Q))) ** .5), damp=4)
    return Shot(w, [b["f"]], dict(hair=dict(r=.0065 if n <= 100 else .0042 if n <= 1500 else .003, mat="hair:" + V.colour)), T=T, goal=lambda x: float(np.abs(x[:, :, 0]).max(1).min()))


# ------------------------------------------------------------------ liquids
def pour(V, prims, k, size, at, d=.021, T=3.6, speed=-1.4, kind=None, goal=None, metal=None):
    w = world(V, prims, kind=kind)
    c = metal or V.pick("paint", "metal:" + V.colour, "metal:" + V.colour, "gold")
    pts = U.block(size, d, at)
    return Shot(w, [], dict(fluid=dict(d=d, mat=c)), T=T, fluid=(pts, d, k, speed), goal=goal or spread)


@machine("tower", "a Tower of Glass Cups", "fill", "liquid", ([10, 40, 90, 160], "{k} Liters"), 4, cam=dict(height=1.95, at=(0, 0, .62)))
def _(k, V):
    """one glass runs over into the next bigger one"""
    prims = []
    for r, z in ((.20, .98), (.34, .56), (.50, .14)):
        prims += [P("funnel", (r * .72, r, .10, .014), (0, 0, z + .10), mat="glass", mu=.1), P("cyl", (r * .74, .014, .004), (0, 0, z), mat=V.metal, mu=.1)]
    prims += [P("cyl", (.045, .5, .004), (0, 0, .5), mat=V.metal)]
    a = .13
    h = k / 1000 / a / a / 1.6
    return pour(V, prims, 12, (a, a, h), (0, 0, 1.50 + h / 2), T=4.0, speed=-1.0, goal=lambda x: float((x[-1][:, 2] < .02).mean()))


@machine("statue", "a Marble Statue", "coat", "liquid", THICK, 6, cam=dict(height=2.0, at=(0, 0, .62)))
def _(k, V):
    """a long pour covers a statue: water runs off, honey stays"""
    st = V.pick("statue", "balls", "rings", "cubes", "cone")
    prims = {"balls": [P("sphere", (r,), (0, 0, z), mat=V.stone, mu=.3) for r, z in ((.33, .31), (.23, .78), (.14, 1.09))],
             "rings": [P("ring", (R, .085), (0, 0, z), mat=V.stone, mu=.3) for R, z in ((.42, .09), (.31, .27), (.20, .44))] + [P("sphere", (.20,), (0, 0, .66), mat=V.metal)],
             "cubes": [P("box", (h, h, h, .03), (0, 0, z), (0, 0, a), V.stone, mu=.3) for h, z, a in ((.30, .30, 0), (.20, .80, 30), (.12, 1.12, 60))],
             "cone": [P("cone", (.50, .04, .42), (0, 0, .42), mat=V.stone, mu=.3), P("sphere", (.13,), (0, 0, .93), mat=V.metal)]}[st]
    return pour(V, prims, k, (.23, .23, 2.1), (0, 0, 2.45), T=3.6)


@machine("tank", "a Swinging Glass Tank", "wave", "liquid", ([95, 40, 0], "Thickness {k}%"), 4)
def _(k, V):
    """a glass tank rocks: waves, or a slow heavy wall of honey"""
    amp, per = V.num("amp", 17, 22), V.num("per", 1.25, 1.5)
    ang = lambda t: amp * math.sin(2 * math.pi * t / per) * min(1, t / .4)                                         # noqa: E731
    hx, hy, h, c = .66, .22, .62, .52

    def part(dx, dy, dz):
        def f(t):
            a = math.radians(ang(t))
            return (dx * math.cos(a) + dz * math.sin(a), dy, c - dx * math.sin(a) + dz * math.cos(a)), (0, math.degrees(a), 0)
        return f
    W = .02
    prims = [P("box", (hx + 2 * W, hy + 2 * W, W, .005), (0, 0, 9), mat=V.metal, mu=.1, move=part(0, 0, -h / 2 - W))]
    prims += [P("box", (hx + 2 * W, W, h / 2, .005), (0, 0, 9), mat="glass", mu=.1, move=part(0, s * (hy + W), 0)) for s in (-1, 1)]
    prims += [P("box", (W, hy, h / 2, .005), (0, 0, 9), mat="glass", mu=.1, move=part(s * (hx + W), 0, 0)) for s in (-1, 1)]
    prims += [P("cyl", (.07, .34, .01), (0, 0, .12), (90, 0, 0), V.stone)]
    return pour(V, prims, k, (1.24, .40, .26), (0, 0, c - h / 2 + .15), T=4.0, speed=0.0, goal=lambda x: float(np.abs(x[::3, :, 0].mean(1)).max()))


# ------------------------------------------------------------------ second set
def polar(R, a, z):
    return R * math.cos(math.radians(a)), R * math.sin(math.radians(a)), z


@machine("rollers", "Two Steel Rollers", "squeeze", "soft", SOFT4, 5, cam=dict(height=2.2, at=(0, 0, .72)))
def _(k, V):
    """two rollers turn against each other and pull the body through the narrow gap"""
    R, gap, z, rpm = .30, V.num("gap", .13, .17), 1.0, V.num("rpm", 26, 34)
    ribs = V.pick("ribs", 0, 6)
    prims = []
    for s in (-1, 1):
        X = s * (R + gap / 2)
        prims.append(P("cyl", (R, .40, .02), (X, 0, z), (90, 0, 0), V.stone if V.pick("same", 0, 1) else V.metal, mu=1.2, move=lambda t, s=s, X=X: ((X, 0, z), (90, -s * rpm * 6 * t, 0))))
        prims += [P("cyl", (.05, .50, .005), (X, 0, z), (90, 0, 0), "steel"), P("box", (.05, .035, z / 2 + .06, .01), (X, .47, z / 2 + .03), mat=V.metal), P("box", (.05, .035, z / 2 + .06, .01), (X, -.47, z / 2 + .03), mat=V.metal)]
        for i in range(ribs):
            prims.append(P("capsule", (.028, .36), (X, 0, z), (90, 0, 0), "gold", mu=1.2,
                           move=lambda t, s=s, X=X, i=i: ((X + R * math.cos(math.radians(s * rpm * 6 * t + i * 60)), 0, z - R * math.sin(math.radians(s * rpm * 6 * t + i * 60)) * 1), (90, 0, 0))))
    w = world(V, prims, sub=26)
    s = V.pick("shape", "Ball", "Cube", "Capsule")
    f = body(V, w, k, (0, 0, z + .56), s, .25, (0, 0, 0), pieces=100, breaks=.8)
    return Shot(w, f, T=3.8, goal=below(z - .3))


@machine("wreck", "a Wrecking Ball", "launch", "angle", ([12, 30, 55, 85], "Swing {k}°"), 5, cam=dict(height=2.3, at=(0, 0, .75)))
def _(k, V):
    """a heavy ball on a rod swings into a tower"""
    L, r, X = 1.25, .16, -.28
    per = 1.10
    a = lambda t: -k * math.cos(math.pi * min(t, 1.9) / per)                                                        # noqa: E731
    top = 1.72
    at = lambda t, d: (X + d * math.sin(math.radians(a(t))), 0, top - d * math.cos(math.radians(a(t))))             # noqa: E731
    prims = [P("sphere", (r,), (9, 0, 0), mat=V.metal, mu=.4, move=lambda t: (at(t, L), (0, -a(t), 0))), P("cyl", (.016, L / 2, .002), (9, 0, 0), mat="steel", move=lambda t: (at(t, L / 2), (0, -a(t), 0))),
             P("cyl", (.035, .62, .005), (X, 0, top), (90, 0, 0), V.metal)]
    prims += [P("cyl", (.035, top / 2, .005), (X, s * .60, top / 2), mat=V.metal) for s in (-1, 1)]
    w = world(V, prims, sub=28, kind="floor" if V.q["stand"] == "floor" else "table")
    if V.pick("tower", 0, 1):
        half, n = (.052,) * 3, V.pick("n", 9, 11)
        w.add_many(half, grid(4, 4, n, half, 0) + (.24, 0, 0), weight=.06, mats=[V.colour, "gold"])
    else:
        half, q, R = (.21, .065, .05), [], []
        for i in range(11):
            for j in (-1, 0, 1):
                q.append((.24, j * .14, .05 + i * .101) if i % 2 == 0 else (.24 + j * .14, 0, .05 + i * .101))
                R.append((0, 0, 0) if i % 2 == 0 else (0, 0, 90))
        w.add_many(half, q, R, weight=.25, mats=[V.colour, "marble"])
    return Shot(w, [], T=3.0, goal=spread)


@machine("galton", "a Glass Pin Board", "flow", "balls", ([10, 50, 200, 420], "{k:,} Balls"), 4, cam=dict(height=2.0, at=(0, 0, .76)))
def _(k, V):
    """balls fall between pins and make a hill at the bottom"""
    r, D = .026, .058
    prims = [P("box", (.66, .012, .80, .004), (0, s * D, .80), mat="glass" if s < 0 else V.stone, mu=.08) for s in (-1, 1)] + [P("box", (.02, D, .80, .004), (s * .66, 0, .80), mat=V.metal, mu=.1) for s in (-1, 1)]
    for i in range(7):
        for j in range(-5, 6):
            x = (j + .5 * (i % 2)) * .118
            if abs(x) < .60:
                prims.append(P("cyl", (.017, D, .002), (x, 0, .66 + i * .105), (90, 0, 0), "gold" if V.metal != "gold" else "chrome", mu=.1))
    prims += [P("box", (.007, D, .22, .002), (x, 0, .23), mat=V.metal, mu=.1) for x in np.arange(-5, 6) * .118]
    w = world(V, prims, sub=20)
    i = np.arange(k)
    q = np.stack([((i % 4) - 1.5) * 2.1 * r, np.where(i % 2, .5, -.5) * r * .8, 1.50 + (i // 4) * 2.1 * r], 1) + np.random.default_rng(5).normal(0, .002, (k, 3))
    w.add_balls(q, r, bounce=.35)

    def pour(w, t, dt):
        up = w.x[:, 2] > 1.48
        w.v[up] = (0, 0, -2.6)
    return Shot(w, [], dict(balls=dict(r=r, mats=["metal:" + V.colour])), T=4.6, goal=lambda x: float(x[-1][:, 2].mean() * 3), force=pour)


@machine("storm", "a Giant Fan", "launch", "speed", ([20, 50, 90, 160], "{k} km/h"), 4, cam=dict(height=2.2, at=(.05, 0, .72)))
def _(k, V):
    """the wind of a big fan against a building of cubes"""
    X, z, v = -1.18, .62, k / 3.6
    a = lambda t: 200 * t * (1 + k / 80)                                                                            # noqa: E731
    prims = [P("ring", (.50, .035), (X, 0, z), (0, 90, 0), V.metal), P("cyl", (.09, .07, .02), (X, 0, z), (0, 90, 0), "gold"), P("box", (.05, .10, .07, .01), (X, 0, .05), mat=V.metal),
             P("box", (.05, .62, .52, .02), (1.38, 0, .52), mat=V.stone, mu=.5)]                     # everything flies against this wall
    for i in range(4):
        prims.append(P("box", (.012, .20, .075, .004), (X, 0, z), mat="chrome", move=lambda t, i=i: ((X, .27 * math.cos(math.radians(a(t) + i * 90)), z + .27 * math.sin(math.radians(a(t) + i * 90))), (a(t) + i * 90, 0, 0))))
    w = world(V, prims, sub=24, kind="floor" if V.q["stand"] == "floor" else "table")
    h = V.pick("h", .05, .06)
    n = V.pick("n", 5, 6)
    if V.pick("form", 0, 1):
        q = np.vstack([grid(n + 2 - i, n + 2 - i, 1, (h,) * 3, i * 2 * h * 1.01) for i in range(n + 2)])
    else:
        q = grid(4, n, 10, (h,) * 3, 0)
    w.add_many((h,) * 3, q + (.25, 0, 0), weight=.08, mats=[V.colour, "gold"] if V.pick("two", 0, 1) else [V.colour, "marble"])

    def blow(w, t, dt):
        d = np.clip((w.x[:, 0] - X) / .3, 0, 1) * np.exp(-((w.x[:, 1] ** 2 + (w.x[:, 2] - z) ** 2) / .55) ** 2) * min(1, t / .5)
        w.v[:, 0] += .00052 / h * d * np.maximum(0, v - w.v[:, 0]) ** 2 * dt
    return Shot(w, [], T=3.4, goal=lambda x: float(np.clip(x[-1][:, 0], -4, 4).mean() * 2), force=blow)


@machine("glassdrop", "Does the Glass Break?", "break", "height", ([.05, .3, .8, 2], "Drop {k} m"), 5)
def _(k, V):
    """a glass thing falls on stone: from very low nothing happens"""
    s = V.pick("shape", "Ball", "Ring", "Star", "Cube")
    b, sp = form(s, .33)
    pad = V.pick("pad", 0, 1)
    prims = [P("cyl", (.55, .06, .02), (0, 0, .06), mat=V.metal if pad else V.stone)]
    w = world(V, prims, sub=24)
    rot = (90, 0, 0) if s in ("Star", "Ring") else (0, 0, 0)
    low = -float((np.asarray(b["v"]) @ __import__("lab_sim").euler(*rot).T)[:, 2].min())
    f = LH.soft_or_glass(w, b, sp * .95, 0, (0, 0, .12 + low + k), "jelly:" + V.colour, rot=rot, breaks=2.0, pieces=130)
    return Shot(w, f, T=2.6, goal=spread)


@machine("spinpaint", "a Spinning Cone", "coat", "liquid", ([0, 120, 300, 600], "{k} RPM"), 5)
def _(k, V):
    """paint falls on a cone that turns: a coat, a skirt, a flying disc"""
    a = lambda t: k * 6 * t                                                                                          # noqa: E731
    f = V.pick("form", 0, 1)
    top = P("cone", (.42, .05, .16), (0, 0, .62), mat=V.stone, mu=.5, move=lambda t: ((0, 0, .62), (0, 0, a(t)))) if f else P("cyl", (.42, .05, .02), (0, 0, .62), mat=V.stone, mu=.5, move=lambda t: ((0, 0, .62), (0, 0, a(t))))
    prims = [top, P("cyl", (.05, .26, .004), (0, 0, .25), mat=V.metal)]
    prims += [P("sphere", (.045,), (9, 0, 0), mat="gold", mu=.5, move=lambda t, i=i: (polar(.34, a(t) + i * 60, .52 if f else .69), (0, 0, 0))) for i in range(6)]
    return pour(V, prims, 55, (.17, .17, 1.9), (0, 0, 2.0), T=3.6)


@machine("dam", "a Breaking Dam", "wave", "liquid", ([95, 40, 0], "Thickness {k}%"), 5)
def _(k, V):
    """a gate goes up and a wall of paint runs through marble pillars"""
    hx, hy = .92, .30
    gate = lambda t: ((-.36, 0, .36 + 1.6 * ease(t, .15, .5) + 7 * ease(t, .5, .9)), (0, 0, 0))                       # noqa: E731  right out of the picture
    prims = glass_tank(hx, hy, .62) + [P("box", (.02, hy, .36, .004), (-.36, 0, .36), mat=V.metal, mu=.1, move=gate), P("cyl", (.02, .5, .003), (9, 0, 0), mat="steel", move=lambda t: ((-.36, 0, gate(t)[0][2] + .84), (0, 0, 0)))]
    what = V.pick("what", "pillars", "balls", "steps")
    if what == "pillars":
        prims += [P("cyl", (.055, .24, .01), (x, y, .24), mat=V.stone, mu=.3) for x, y in ((.05, -.15), (.05, .15), (.28, 0), (.50, -.15), (.50, .15))]
    elif what == "balls":
        prims += [P("sphere", (r,), (x, y, r), mat=V.stone, mu=.3) for x, y, r in ((.10, .05, .17), (.48, -.08, .13), (.72, .12, .10))]
    else:
        prims += [P("box", (.10, hy, .05 * (i + 1), .01), (.25 + i * .2, 0, .05 * (i + 1)), mat=V.stone, mu=.3) for i in range(3)]
    return pour(V, prims, k, (.50, .56, .58), (-.65, 0, .30), T=3.8, speed=0.0, kind="table", goal=lambda x: float(x[-1][:, 0].mean()))


@machine("crane", "a Magnet Crane", "magnet", "magnet", ([10, 35, 70, 100], "Magnet {k}%"), 4, cam=dict(height=1.90, at=(0, 0, .70)))
def _(k, V):
    """a magnet comes down to a box of steel balls, lifts what it can, and lets go"""
    zt = lambda t: 1.35 - .62 * ease(t, .1, .8) + .62 * ease(t, 1.5, 2.3)                                           # noqa: E731
    head = V.pick("head", "cyl", "sphere")
    prims = glass_tank(.50, .50, .36) + [P(head, (.24, .06, .02) if head == "cyl" else (.17,), (0, 0, 9), mat=V.stone if head == "cyl" else "gold", mu=.9, move=lambda t: ((0, 0, zt(t)), (0, 0, 0))),
                                         P("cyl", (.03, .8, .004), (0, 0, 9), mat="steel", move=lambda t: ((0, 0, zt(t) + .85), (0, 0, 0)))]
    w = world(V, prims, sub=20)
    r = .042
    w.add_balls(grid(11, 11, 4, (r,) * 3, .002, 1.05), r, bounce=.1)

    def pull(w, t, dt):
        if not .5 < t < 2.75:
            return
        d = np.array([0, 0, zt(t)]) - w.x
        q = (d * d).sum(1)
        w.v += d / np.sqrt(q)[:, None] * np.minimum(190.0, .16 * k / (q + .02))[:, None] * dt
        w.v *= 1 - min(.5, 5 * dt) * (q < .13)[:, None]
    return Shot(w, [], dict(balls=dict(r=r, mats=["metal:" + V.colour])), T=3.5, goal=lambda x: float(x[int(len(x) * .72)][:, 2].mean() * 2), force=pull)


@machine("fountain", "a Ball Fountain", "launch", "speed", ([2.5, 3.5, 4.5, 5.4], "{k} m/s"), 4, cam=dict(height=2.3, at=(0, 0, .78)))
def _(k, V):
    """balls shoot out of a hole in the stone, higher and higher"""
    r, R = .036, .13
    w = world(V, [P("ring", (R + .03, .035), (0, 0, .02), mat="gold", mu=.1)] + [glass_tube(.62, 0, V.num("rim", .20, .34), .016), P("ring", (.62, .03), (0, 0, .02), mat=V.metal)], hole=R, sub=22)
    n, per = 900, 7
    i = np.arange(n)
    a = np.radians((i % per) * 60)
    rad = np.where(i % per == 6, 0, 2.15 * r)
    q = np.stack([rad * np.cos(a), rad * np.sin(a), -.15 - (i // per) * 5.0 * r], 1)
    w.add_balls(q, r, bounce=.45)
    rng = np.random.default_rng(3)
    side = rng.normal(0, .075, (n, 2)) * k
    out = np.zeros(n, bool)

    def jet(w, t, dt):
        inn = ~out & (w.x[:, 2] < .04)
        w.v[inn] = (0, 0, k)
        now = ~out & (w.x[:, 2] >= .04)
        w.v[now, :2] = side[now]
        out[now] = True
        w.v[:, 2] = np.minimum(w.v[:, 2], k)                 # pushed by the next ones nothing flies higher than it was shot
        w.x[inn, :2] = q[inn, :2]
    return Shot(w, [], dict(balls=dict(r=r, mats=["metal:" + V.colour])), T=3.4, goal=lambda x: float(np.percentile(x[len(x) // 2][:, 2], 98) * 2), force=jet)


@machine("spiral", "a Marble Spiral", "flow", "balls", ([20, 60, 150, 400], "{k:,} Balls"), 4, cam=dict(height=2.35, at=(0, 0, .78)))
def _(k, V):
    """balls run down a spiral track around a column"""
    r, R, turns, n, z0, z1 = .042, .50, 1.5, 30, .10, 1.35
    prims = [P("cyl", (.12, .74, .02), (0, 0, .74), mat=V.stone), P("sphere", (.17,), (0, 0, 1.58), mat=V.metal)]
    L = 2 * math.pi * R * turns / n
    slope = math.degrees(math.atan2((z1 - z0) / turns / 2 / math.pi, R))
    for i in range(n):
        b = 360 * turns * i / n
        z = z0 + (z1 - z0) * i / n
        x, y, _ = polar(R, b, 0)
        for rr, hx, hz, up, m in ((R, .11, .012, 0, V.stone), (R + .115, .012, .05, .03, V.metal)):
            x, y, _ = polar(rr, b, 0)
            prims.append(P("box", (hx, L * rr / R / 2 + .012, hz, .003), (x, y, z + up), (slope, 0, b), m, mu=.0))
    w = world(V, prims, sub=22)
    q = []
    for i in range(k):                                       # they wait in a row above the start of the track
        b = 360 * turns - 12 - (i // 2) * (2.15 * r / R) * 57.3 if k <= 120 else 360 * turns - 12 - ((i // 2) % 60) * (2.15 * r / R) * 57.3
        z = z0 + (z1 - z0) * b / 360 / turns + r + .02 + (0 if k <= 120 else (i // 120) * 2.1 * r)
        q.append(polar(R - .035 + .085 * (i % 2) - .01, b, z))
    w.add_balls(np.array(q), r, bounce=.2)
    return Shot(w, [], dict(balls=dict(r=r, mats=["metal:" + V.colour])), T=4.6, goal=lambda x: float((x[int(len(x) * .5)][:, 2] < .1).sum()) / 20)


@machine("pane", "a Glass Wall", "break", "speed", ([2, 5, 9, 16], "{k} m/s"), 5)
def _(k, V):
    """a ball flies against a pane of glass"""
    z, n = .52, V.pick("panes", 1, 2, 3)
    prims = [P("funnel", (.15, .15, .26, .03), (-1.30, 0, z), (0, 90, 0), V.stone, mu=.05), P("box", (.18, .14, z / 2 - .09, .03), (-1.30, 0, z / 2 - .09), mat=V.metal)]
    X = [.05 + .32 * i for i in range(n)]
    for x in X:
        prims += [P("box", (.045, .030, .52, .01), (x, s * .47, .52), mat=V.stone if s > 0 else "glass") for s in (-1, 1)] + [P("box", (.035, .42, .02, .005), (x + s * .085, 0, .02), mat="gold") for s in (-1, 1)]
    w = world(V, prims, sub=30, kind="floor" if V.q["stand"] == "floor" else "table")
    b, f = S.block(.045, .425, .46, .008, 10), []
    for i, x in enumerate(X):
        f += LH.soft_or_glass(w, b, .0285, 0, (x, 0, .475), "jelly:" + V.colour, breaks=3.4, pieces=80, centre=(0, 0, .05), weight=1.6)
    f += steel(w, .115, (-1.25, 0, z), 3.0)
    b = w.bodies[-1]

    def shoot(w, t, dt):
        if t <= .25:
            w.v[b["a"]:b["b"]] = 0
            if t + dt > .25:
                w.v[b["a"]:b["b"]] = (k, 0, 3.0 / k)
    return Shot(w, f, T=2.8, goal=spread, force=shoot)


@machine("hammer", "a Giant Golden Hammer", "press", "soft", SOFT4, 5, cam=dict(height=2.3, at=(-.1, 0, .72)))
def _(k, V):
    """a hammer swings down, twice"""
    X, H, L = -1.05, .31, 1.05
    def a(t):                                                # degrees above the flat position
        return 62 * (1 - ease(t, .35, .62)) + 55 * ease(t, .95, 1.6) - 55 * ease(t, 1.75, 2.0) + 60 * ease(t, 2.3, 3.0)
    at = lambda t, d, up=0: (X + d * math.cos(math.radians(a(t))) - up * math.sin(math.radians(a(t))), 0, H + d * math.sin(math.radians(a(t))) + up * math.cos(math.radians(a(t))))      # noqa: E731
    head = V.pick("head", "cyl", "box")
    prims = [P(head, (.19, .20, .03) if head == "cyl" else (.17, .17, .20, .03), (9, 0, 0), mat="gold", mu=.4, move=lambda t: (at(t, L), (0, -a(t), 0))),
             P("cyl", (.035, .47, .005), (9, 0, 0), mat=V.stone, move=lambda t: (at(t, .45), (0, 90 - a(t), 0))), P("cyl", (.05, .16, .005), (X, 0, H), (90, 0, 0), V.metal)]
    prims += [P("box", (.06, .03, H / 2 + .04, .01), (X, s * .13, H / 2), mat=V.metal) for s in (-1, 1)] + [P("cyl", (.36, .03, .01), (L + X, 0, .03), mat=V.metal)]
    w = world(V, prims, sub=30, kind="floor" if V.q["stand"] == "floor" else "table")
    s = V.pick("shape", "Ball", "Cube", "Ring", "Star")
    f = body(V, w, k, (L + X, 0, .06 + (.25 if s == "Ball" else .22 if s == "Cube" else .13)), s, .25 if s != "Ring" else .30, pieces=120, breaks=1.0)
    return Shot(w, f, T=3.4, goal=spread)


# ------------------------------------------------------------------ steps, twist, heavy weights
def steps(V, n, rise, run, x0=-.62, half=.46, mat=None):
    """a staircase from the left (high) to the right (low)"""
    return [P("box", (run / 2, half, rise * (n - i) / 2, .012), (x0 + run * (i + .5), 0, rise * (n - i) / 2), mat=mat or (V.stone if i % 2 == 0 or V.pick("mix", 0, 1) else V.metal), mu=.45) for i in range(n)]


@machine("stairs", "a Marble Staircase", "chain", "soft", SOFT4, 5, cam=dict(height=2.1, at=(0, 0, .62)))
def _(k, V):
    """the character is pushed over the edge and goes down the steps: it bursts, bounces or crawls"""
    n = V.pick("n", 4, 5)
    rise, run = .76 / n, 1.12 / n
    prims = steps(V, n, rise, run)
    z0 = rise * n
    prims += [P("box", (.03, .36, .17, .02), (9, 0, 0), mat=V.metal, mu=.2, move=lambda t: ((-.68 + .44 * ease(t, .2, .75) - .44 * ease(t, 1.1, 1.7), 0, z0 + .19), (0, 0, 0))),
              P("box", (.06, .46, (z0 + .30) / 2, .02), (-.80, 0, (z0 + .30) / 2), mat=V.stone, mu=.4)]
    w = world(V, prims, kind="floor" if V.q["stand"] == "floor" else "table")
    s = V.pick("shape", "Ball", "Cube", "Capsule", "Ring")
    f = body(V, w, k, (-.40, 0, z0 + .24), s, .22, (90, 0, 0) if s in ("Capsule", "Ring") else (0, 0, 0), pieces=100, breaks=.8)
    return Shot(w, f, T=3.6, goal=spread)


@machine("cascade", "a Round Staircase", "coat", "liquid", ([15, 40, 65, 90], "Thickness {k}%"), 5, cam=dict(height=2.05, at=(0, 0, .60)))
def _(k, V):
    """paint falls on round steps and runs down from one to the next"""
    n = V.pick("n", 3, 4, 5)
    form_ = V.pick("form", "cyl", "box", "cyl")
    prims = []
    for i in range(n):
        r, h = .66 - .50 * i / n, .72 / n
        prims.append(P("cyl", (r, h / 2, .015), (0, 0, h * (i + .5)), mat=V.stone if i % 2 == 0 else V.metal, mu=.3) if form_ == "cyl" else
                     P("box", (r * .82, r * .82, h / 2, .015), (0, 0, h * (i + .5)), (0, 0, 45 + 22 * i), V.stone if i % 2 == 0 else V.metal, mu=.3))
    return pour(V, prims, k, (.20, .20, 2.0), (0, 0, 1.95), T=3.6, speed=-.6)


@machine("melt", "Marble Balls", "coat", "liquid", ([95, 70, 40, 5], "Heat {k}"), 5, cam=dict(height=1.9, at=(0, 0, .58)))
def _(k, V):
    """a thick golden plate comes down on marble balls and melts over them"""
    way = V.pick("under", "four", "one", "three", "ring")
    r, z = (.30, .30) if way == "one" else (.17, .40)
    prims = [P("sphere", (r,), (0, 0, z + .12), mat=V.stone, mu=.3)] if way == "one" else []
    if way in ("four", "three"):
        n = 4 if way == "four" else 3
        prims += [P("sphere", (r,), (.25 * math.cos(2 * math.pi * i / n + .5), .25 * math.sin(2 * math.pi * i / n + .5), z), mat=V.stone, mu=.3) for i in range(n)]
        prims += [P("cyl", (.03, .12, .004), (p["pos"][0], p["pos"][1], .12), mat="steel") for p in list(prims)]
    if way == "ring":
        prims += [P("ring", (.30, .10), (0, 0, .42), mat=V.stone, mu=.3)] + [P("cyl", (.03, .17, .004), (.30 * math.cos(a), .30 * math.sin(a), .17), mat="steel") for a in (.5, 2.6, 4.7)]
    if way == "one":
        prims += [P("cyl", (.05, .07, .004), (0, 0, .07), mat="steel")]
    return pour(V, prims, k, (.92, .92, .13), (0, 0, 1.12), T=3.6, speed=-.8, metal=V.pick("melted", "gold", "gold", "metal:" + V.colour))


@machine("slab", "a Falling Steel Ball", "press", "soft", SOFT4, 5, cam=dict(height=1.95, at=(0, 0, .62)))
def _(k, V):
    """a heavy steel ball falls on a clear block: it bursts, throws the ball back, or takes it in"""
    w = world(V, [P("cyl", (.62, .035, .012), (0, 0, .035), mat=V.metal, mu=.8)], sub=30)
    a, h = V.num("a", .36, .42), V.num("h", .20, .26)
    b = S.block(a, a, h, .05, 20)
    f = LH.soft_or_glass(w, b, a / 6.4, k and round(8 + .62 * k), (0, 0, .07 + h + .004), "jelly:" + V.colour, rot=(0, 0, V.pick("turn", 0, 45, 20)), weight=1.4, breaks=.5, pieces=130)
    f = f + steel(w, .165, (.01, .01, 1.50), 5.0, "gold" if V.metal == "chrome" else "chrome")
    return Shot(w, f, T=3.0, goal=spread)


@machine("drop", "a Tower of Tiny Cubes", "break", "weight", ([1, 10, 100, 1000], "{k:,} kg"), 5, cam=dict(height=2.05, at=(0, 0, .64)))
def _(k, V):
    """a weight falls on a tower of tiny cubes: it bounces off, or nothing is left"""
    r = {1: .10, 10: .14, 100: .19, 1000: .25}[k]
    w = world(V, [], sub=36, kind="floor" if V.q["stand"] == "floor" else None)
    h = .054
    form_ = V.pick("form", "tower", "pyramid")
    q = grid(7, 7, 9, (h,) * 3, 0)
    if form_ == "pyramid":
        q = grid(9, 9, 8, (h,) * 3, 0)
        q = q[np.maximum(np.abs(q[:, 0]), np.abs(q[:, 1])) < 9.3 * h - q[:, 2] * .50]
    w.add_many((h,) * 3, q, weight=.08, mats=[V.colour, V.pick("second", "gold", "marble", V.colour)])
    f = steel(w, r, (.02, .01, q[:, 2].max() + r + .32), {1: .02, 10: .2, 100: 3, 1000: 90}[k], mat=V.metal if V.metal in ("chrome", "gold", "steel") else "chrome")
    return Shot(w, f, T=2.8, goal=spread)


@machine("twist", "a Twisting Machine", "press", "speed", ([0, 0.5, 1, 1.5], "{k} Turns"), 4, cam=dict(height=1.95, at=(0, 0, .62)))
def _(k, V):
    """a jelly column between two discs with teeth: the upper disc presses down and turns"""
    H, s = .76, V.pick("form", "block", "round")
    z = lambda t: H + .16 - .14 * ease(t, .15, .5) - .10 * ease(t, .6, 2.0) + .50 * ease(t, 2.6, 3.1)              # noqa: E731
    a = lambda t: 360 * k * ease(t, .6, 2.3)                                                                      # noqa: E731
    prims = [P("cyl", (.40, .05, .02), (0, 0, .05), mat=V.metal, mu=1.6), P("cyl", (.40, .05, .02), (0, 0, 9), mat=V.metal, mu=1.6, move=lambda t: ((0, 0, z(t) + .15), (0, 0, a(t)))),
             P("cyl", (.05, .6, .005), (0, 0, 9), mat="steel", move=lambda t: ((0, 0, z(t) + .80), (0, 0, a(t))))]
    for i in range(4):
        g = math.radians(45 + 90 * i)
        x, y = .27 * math.cos(g), .27 * math.sin(g)
        prims.append(P("box", (.022, .09, .055, .01), (x, y, .14), (0, 0, 45 + 90 * i), V.metal, mu=1.6))
        prims.append(P("box", (.022, .09, .055, .01), (0, 0, 9), mat=V.metal, mu=1.6, move=lambda t, i=i: ((.27 * math.cos(math.radians(45 + 90 * i + a(t))), .27 * math.sin(math.radians(45 + 90 * i + a(t))), z(t) + .06), (0, 0, 45 + 90 * i + a(t)))))
    w = world(V, prims, sub=30)
    b = S.block(.185, .185, H / 2, .03, 18) if s == "block" else S.capsule(.215, H / 2 - .215, 34)
    i = w.add_body(b["inside"], b["size"], .052, 55, b["v"], b["n"], (0, 0, .11 + H / 2), mat="jelly:" + V.colour, hold=0)
    q = w.bodies[i]
    I = np.arange(q["a"], q["b"])
    X0 = w.x[I].copy()
    up, low = X0[:, 2] > X0[:, 2].max() - .10, X0[:, 2] < X0[:, 2].min() + .10

    def grip(w, t, dt):                                      # the teeth hold both ends until the disc goes up
        w.x[I[low]] = X0[low]
        w.v[I[low]] = 0
        if t < 2.55:
            g = math.radians(a(t))
            c, n = math.cos(g), math.sin(g)
            p = X0[up]
            w.x[I[up]] = np.stack([p[:, 0] * c - p[:, 1] * n, p[:, 0] * n + p[:, 1] * c, p[:, 2] + z(t) - z(0)], 1)
            w.v[I[up]] = 0
    return Shot(w, [b["f"]], T=3.6, goal=lambda x: float(x[-1][:, 2].std()), force=grip)


# ------------------------------------------------------------------ keys
def is_goal(key):
    return key.startswith("goal:")


def parse(key):
    """-> machine, variant number, dress"""
    a, _, d = key[5:].partition("@")
    m, _, n = a.partition("~")
    q = dict(colour="red", look="beige", light="soft", stand="square", rounds=0, slow=1.35, only=None, stone="", metal="")
    for x in d.split(",") if d else []:
        if x in COLOURS:
            q["colour"] = x
        elif x[:2] == "l-":
            q["light"] = x[2:]
        elif x[:2] == "t-":
            q["stone"] = x[2:]
        elif x[:2] == "m-":
            q["metal"] = x[2:]
        elif x[:2] == "s-":
            q["stand"] = x[2:]
        elif x[0] == "r" and x[1:].isdigit():
            q["rounds"] = int(x[1:])
        elif x[0] == "k" and x[1:].replace("-", "").isdigit():
            q["only"] = [int(i) for i in x[1:].split("-")]   # only these settings of the machine
        elif x[0] == "x" and x[1:].replace(".", "").isdigit():
            q["slow"] = float(x[1:])
        else:
            q["look"] = x
    return m, int(n or 0), q


def levels(key):
    m, _, q = parse(key)
    L, lab, n = ALL[m]["levels"], ALL[m]["label"], q["rounds"]
    if q["only"]:
        L = [L[i] for i in q["only"] if i < len(L)]
    elif n and 2 <= n < len(L):
        L = [L[round(i * (len(L) - 1) / (n - 1))] for i in range(n)]
    return L, lab


def build(key, k):
    m, n, q = parse(key)
    return ALL[m]["fn"](k, Variant(m, n, q))


def run(shot):
    """-> F: every moment of the round"""
    if shot.fluid:
        pts, d, visc, speed = shot.fluid
        return U.run(shot.w, pts, d, visc, shot.T, sub=max(5, round(7 * 30 / shot.w.fps)), speed=(0, 0, speed))
    from lab_scenes import calm
    return shot.w.run(shot.T + 1.6, forces=shot.force, watch=lambda w, t: t > 1.6 and calm(w, t))


def cloud(F):
    """all things that move by physics as points: frames x n x 3"""
    n = F["frames"]
    A = [np.asarray(F[a]).reshape(n, -1, 3) for a in ("manyp", "balls", "fluid") if a in F and len(F[a])]
    A += [np.asarray(F["hair"]).reshape(n, -1, 3)[:, ::7]] if len(F.get("hair", [])) else []
    return np.concatenate(A + [s.reshape(n, -1, 3)[:, ::3] for s in F["skins"]], 1)


def play(key, k, stem):
    """physics of one round -> files for Blender and the facts for sound, picture and judge"""
    shot, q = build(key, k), parse(key)[2]
    F = run(shot)
    X = cloud(F)
    g = shot.goal(np.where(X < -3.5, np.nan, X) if np.isnan(X).any() else X) if shot.goal else 0.0
    m, v, _ = parse(key)
    c, V = {**dict(height=1.85, at=(0, 0, .56)), **ALL[m]["cam"], **shot.cam}, Variant(m, v, q)      # every scene has its own view, all rounds the same one
    c = {**dict(az=V.pick("az", 0, 0, -14, 14, -24, 24), tilt=V.pick("tilt", 9, 13, 13, 18, 25)), **c}
    r = LH.pack(shot.w, F, shot.faces, shot.pic, stem, c, q["look"], q["slow"], light=q["light"], hold=20 if k == levels(key)[0][-1] else 13)
    return dict(r, goal=float(np.nan_to_num(g)))


def name(key):
    m = parse(key)[0]
    q = ALL[m]
    L = levels(key)[0]                                       # the rounds that are really shown
    if "title" in q:                                         # a combination of the idea mixer
        return q["title"](L)
    first = {"soft": "Glass to Jelly" if L[0] == 0 else "Hard to Soft", "weight": f"{L[0]:,} kg to {L[-1]:,} kg", "speed": "Slow to Fast", "balls": f"{L[0]:,} to {L[-1]:,} Balls",
             "cubes": f"{LS.words('{k:,} Cubes', L[0])} to {L[-1]:,}", "size": "Big to Small Balls", "magnet": "Steel Balls vs",
             "hair": "Brush Ball vs", "liquid": "Liquid Paint vs", "chain": "Big to Small Gaps", "angle": "Small to Big Swing", "height": "Low to High"}[q["kind"]]
    if m == "melt":
        first = "Melting Gold vs"
    return f"{first} {q['words']}" if first.endswith("vs") else f"{first}: {q['words'][0].upper() + q['words'][1:]}"


sys.modules.setdefault("lab_goal", sys.modules[__name__])
import lab_element  # noqa: E402,F401  grass, water, lava, magnet, gears
import lab_blend  # noqa: E402,F401  the combinations of the idea mixer
# every maker (clip, whole video, thumbnail) knows these experiments
import lab_make as M  # noqa: E402
import lab_mix  # noqa: E402,F401
import lab_scenes as LS  # noqa: E402

_levels, _play = LS.levels, M.play
LS.levels = lambda key: levels(key) if is_goal(key) else _levels(key)
M.play = lambda key, k, stem: (play if is_goal(key) else _play)(key, k, stem)


def sketch(key, w=210, h=170, moments=7):
    import cv2
    rows = []
    for k in levels(key)[0]:
        import time
        t = time.time()
        shot = build(key, k)
        F = run(shot)
        X, n = cloud(F), F["frames"]
        g = shot.goal(X)
        pics = []
        for f in np.linspace(0, n - 1, moments).astype(int):
            im = np.zeros((h, w, 3), np.uint8)
            to = lambda p: (int(w / 2 + p[0] * w / 3.9), int(h * .80 - (p[2] + .25 * p[1]) * w / 3.9))              # noqa: E731
            for i, q in enumerate(shot.w.prims):
                a, R = F["pos"][f][i], F["rot"][f][i]
                s = q["size"]
                hx = {"box": s[:3], "holed": s[:3]}.get(q["kind"]) or (s[0], s[0], s[1] if q["kind"] in ("cyl",) else s[0])
                if q["kind"] in ("funnel", "cone"):
                    hx = (max(s[0], s[1]), max(s[0], s[1]), s[2])
                if q["kind"] == "ring":
                    hx = (s[0] + s[1], s[0] + s[1], s[1])
                C = np.array([[x, 0, z] for x, z in ((-hx[0], -hx[2]), (hx[0], -hx[2]), (hx[0], hx[2]), (-hx[0], hx[2]))]) @ np.asarray(R).T + a
                if q["kind"] in ("funnel", "cone"):
                    C = np.array([[-s[0], 0, -s[2]], [s[0], 0, -s[2]], [s[1], 0, s[2]], [-s[1], 0, s[2]]]) @ np.asarray(R).T + a
                cv2.polylines(im, [np.array([to(p) for p in C])], True, (110, 110, 110), 1)
            for p in X[f][::max(1, X.shape[1] // 900)]:
                cv2.circle(im, to(p), 1, (90, 200, 255), -1)
            pics.append(im)
        cv2.putText(pics[0], f"{k} g={g:.2f} {n / 30:.1f}s cpu{time.time() - t:.0f}", (3, 11), 0, .36, (255, 255, 255), 1)
        rows.append(np.hstack(pics))
    return np.vstack(rows)


if __name__ == "__main__":
    import cv2
    if sys.argv[1] == "sketch":
        for key in sys.argv[3:]:
            f = sys.argv[2].replace(".jpg", "_" + key[5:].split("@")[0] + ".jpg")
            cv2.imwrite(f, sketch(key))
            print(f, flush=True)
