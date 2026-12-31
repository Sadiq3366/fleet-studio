"""The idea mixer: ACTION . PLACE . THING = one experiment ("spin.spikes.jelly": jelly on a turning bed of spikes).

Every combination becomes a machine of lab_goal ("goal:spin.spikes.jelly~VARIANT@dress"), so camera, judge, slow motion, title
and thumbnail work as for the hand-made ones. Only combinations that were looked at and found good are used (lab_blend.json),
and a combination is used in one video and never again (lab_direct.choose)."""
import json
import math
import os

import numpy as np

import lab_goal as LG
import lab_hero as LH
import lab_shapes as S
from lab_goal import P, Shot, ease, form, posts, spread, steel, world
from lab_sim import euler

# ---------------------------------------------------------------- places: V -> dict(prims, top = where a thing is put on, ...)
PLACES = {}


def place(name, words, on=("fall",), start=(0, 0), top=.8, reach=.22, press=None, wide=False, round_=False, stand=None, push=0.0, height=2.0, z=.62, turning=""):
    """on = what can happen here, start = x and y where a thing arrives, top = height of its lowest point, reach = how wide a crowd may be,
    press = (radius, lowest height) of the plunger, push = speed to the right at the start, turning = words when the place itself turns"""
    def put(fn):
        PLACES[name] = dict(fn=fn, words=words, on=on, start=start, top=top, reach=reach, press=press, wide=wide, round=round_, stand=stand, push=push, height=height, z=z, turning=turning or words)
        return fn
    return put


ALLON = ("fall", "press", "strike", "spin", "shake")


@place("stairs", "Marble Stairs", start=(-.64, 0), top=1.02, reach=.16, wide=True, stand="table", push=.9)
def _(V):
    n = V.pick("n", 5, 6, 7)
    return [P("box", (1.30 / n / 2, .40, (.90 - .76 * i / (n - 1)) / 2, .012), (-.68 + 1.30 / n * i, 0, (.90 - .76 * i / (n - 1)) / 2), mat=V.stone if i % 2 == 0 or V.pick("two", 0, 1) else V.metal, mu=.3) for i in range(n)]


@place("hoop", "a Golden Ring", ("fall", "press", "strike", "shake"), top=.92, press=(.19, .52))
def _(V):
    R = V.num("R", .23, .26)
    return [P("ring", (R + .03, .04), (0, 0, .84), mat="gold", mu=.08)] + posts(R + .03, .84, 4, .022, V.metal)


@place("bars", "Steel Bars", ALLON, top=.60, press=(.36, .70), height=1.6, z=.46, turning="Spinning Steel Bars")
def _(V):
    gap = V.num("gap", .17, .20)
    A = [P("capsule", (.032, .46), ((i - 2) * gap, 0, .52), (90, 0, 0), V.metal, mu=.15) for i in range(5)]
    return A + [P("box", (2 * gap + .06, .03, .04, .01), (0, s * .47, .52), mat=V.metal) for s in (-1, 1)] + [P("cyl", (.03, .24, .004), (sx * 2 * gap, sy * .47, .24), mat=V.stone) for sx in (-1, 1) for sy in (-1, 1)]


@place("funnel", "a Glass Funnel", ("fall", "press", "strike", "shake"), top=1.0, reach=.26, press=(.11, .55), round_=True)
def _(V):
    r = V.num("r", .13, .16)
    return [P("funnel", (r, .50, .24, .016), (0, 0, .92), mat="glass", mu=.08), P("ring", (.50, .025), (0, 0, 1.17), mat=V.metal), P("ring", (r + .02, .022), (0, 0, .67), mat=V.metal, mu=.08)] + posts(.50, 1.15, 3, .02, V.metal, 90)


@place("spikes", "a Bed of Spikes", ALLON, top=.42, press=(.45, .50), turning="a Spinning Bed of Spikes")
def _(V):
    d, h = V.num("d", .19, .24), V.num("h", .30, .38)
    return [P("box", (2.5 * d, 2.5 * d, .02, .01), (0, 0, .02), mat=V.stone)] + [P("cone", (.075, .010, h / 2), ((i - 2) * d, (j - 2) * d, .04 + h / 2), mat=V.metal, mu=.2) for i in range(5) for j in range(5)]


@place("spheres", "Marble Balls", ALLON, top=.68, press=(.42, .80), turning="Spinning Marble Balls")
def _(V):
    r = .185
    return [P("sphere", (r,), (x * r * 1.02, y * r * 1.02, r), mat=V.stone, mu=.25) for x in (-1, 1) for y in (-1, 1)] + [P("sphere", (r,), (0, 0, r + r * 1.43), mat=V.metal, mu=.25)]


@place("columns", "Stone Columns", ALLON, top=.82, press=(.42, .84), turning="Spinning Stone Columns")
def _(V):
    d = V.num("d", .24, .29)
    return [P("cyl", (.065, h / 2, .015), ((i - 1) * d, (j - 1) * d, h / 2), mat=V.stone if (i + j) % 2 else V.metal, mu=.3) for i in range(3) for j in range(3) for h in [.45 + .33 * (((i * 3 + j) * 7) % 9) / 9]]


@place("bowl", "a Glass Bowl", ALLON, top=.36, reach=.30, press=(.24, .34), round_=True, turning="a Spinning Bowl")
def _(V):
    t = V.num("t", .52, .62)
    return [P("funnel", (.16, t, .22, .03), (0, 0, .28), mat="glass", mu=.5), P("cyl", (.19, .035, .01), (0, 0, .05), mat=V.metal, mu=.5)]


@place("dome", "a Marble Dome", ("fall", "spin", "press"), top=.80, press=(.36, .87), round_=True, turning="a Spinning Dome")
def _(V):
    r = V.num("r", .38, .46)
    return [P("sphere", (r,), (0, 0, .78 - r), mat=V.stone, mu=.4), P("ring", (r * .9, .03), (0, 0, .04), mat=V.metal)]


@place("zigzag", "Zigzag Ramps", start=(-.40, 0), top=1.36, reach=.12, wide=True, stand="table", height=2.3, z=.78)
def _(V):
    a, A = V.num("a", 15, 20), []
    for i, z in enumerate((1.18, .78, .38)):
        s = 1 if i % 2 == 0 else -1
        A += [P("box", (.52, .24, .02, .008), (-.12 * s, 0, z), (0, s * a, 0), V.stone, mu=.12)] + [P("box", (.52, .012, .05, .004), (-.12 * s, y * .25, z + .03), (0, s * a, 0), V.metal, mu=.05) for y in (-1, 1)]
        A += [P("cyl", (.022, z / 2, .004), (-.12 * s, y * .27, z / 2), mat=V.metal) for y in (-1, 1)]
    return A + [P("box", (.02, .28, .34, .008), (.66, 0, .80), mat="glass", mu=.05), P("box", (.02, .28, .34, .008), (-.66, 0, .44), mat="glass", mu=.05)]


@place("pins", "a Wall of Pins", top=1.34, reach=.15, stand="table", height=2.2, z=.72)
def _(V):
    D, A = .24, [P("box", (.62, .02, .66, .01), (0, .27, .70), mat=V.stone, mu=.05), P("box", (.62, .012, .66, .004), (0, -.26, .70), mat="glass", mu=.03)]
    g = V.num("g", .30, .35)
    for i, z in enumerate((1.12, .84, .56, .28)):
        A += [P("cyl", (.045, D, .006), ((j + .5 * (i % 2)) * g, 0, z), (90, 0, 0), V.metal, mu=.08) for j in range(-2, 3) if abs((j + .5 * (i % 2)) * g) < .60]
    return A


@place("ring", "a Standing Stone Ring", ("fall", "spin", "press", "shot"), top=1.04, press=(.30, 1.12), turning="a Spinning Stone Ring")
def _(V):
    return [P("ring", (.42, V.num("r", .075, .10)), (0, 0, .52), (90, 0, 0), V.stone, mu=.3), P("box", (.20, .14, .03, .01), (0, 0, .03), mat=V.metal)]


@place("discs", "Round Steps", ("fall", "spin", "shake", "press", "strike"), top=.68, press=(.30, .78), round_=True, turning="Spinning Round Steps")
def _(V):
    n = V.pick("n", 3, 4)
    return [P("cyl", (.64 - .44 * i / (n - 1), .32 / n, .015), (0, 0, .64 / n * (i + .5)), mat=V.stone if i % 2 == 0 else V.metal, mu=.3) for i in range(n)]


@place("cone", "a Marble Cone", ("fall", "spin"), top=.84, round_=True, turning="a Spinning Cone")
def _(V):
    return [P("cone", (V.num("r", .42, .52), .03, .40), (0, 0, .40), mat=V.stone, mu=.25), P("sphere", (.05,), (0, 0, .80), mat=V.metal, mu=.2)]


@place("pair", "Two Golden Balls", ("fall", "press", "strike", "spin", "shot"), top=.72, press=(.34, .74), turning="Two Spinning Golden Balls")
def _(V):
    g, r = V.num("g", .08, .13), .24
    return [P("sphere", (r,), (s * (r + g / 2), 0, .44), mat="gold", mu=.25) for s in (-1, 1)] + [P("cyl", (.06, .11, .01), (s * (r + g / 2), 0, .11), mat=V.stone) for s in (-1, 1)]


@place("slide", "a Long Slide", start=(-.62, 0), top=1.06, reach=.14, wide=True, stand="table", height=2.1)
def _(V):
    a = V.num("a", 24, 30)
    A = [P("box", (.80, .26, .025, .01), (-.18, 0, .60), (0, a, 0), V.stone, mu=.06)] + [P("box", (.80, .015, .06, .005), (-.18, s * .27, .645), (0, a, 0), V.metal, mu=.03) for s in (-1, 1)]
    A += [P("cyl", (.035, .42, .004), (-.70, s * .20, .40), mat=V.metal) for s in (-1, 1)]
    k = V.pick("end", "balls", "pins")
    return A + ([P("sphere", (.10,), (.92, y * .22, .10), mat=V.metal, mu=.2) for y in (-1, 0, 1)] if k == "balls" else [P("cyl", (.035, .20, .01), (.92, y * .16, .20), mat=V.metal, mu=.2) for y in (-1.5, -.5, .5, 1.5)])


@place("log", "a Stone Roll", ("fall", "strike", "press", "shot"), top=.62, press=(.36, .70))
def _(V):
    r = V.num("r", .24, .30)
    return [P("cyl", (r, .46, .02), (0, 0, .60 - r), (90, 0, 0), V.stone, mu=.35)] + [P("box", (.06, .05, (.60 - r) / 2, .01), (0, s * .53, (.60 - r) / 2), mat=V.metal) for s in (-1, 1)] + [P("cyl", (.05, .57, .01), (0, 0, .60 - r), (90, 0, 0), V.metal)]


@place("wheel", "a Turning Wheel", top=1.30, reach=.18, height=2.2, z=.74)
def _(V):
    z, rpm, n = .66, V.num("rpm", 20, 32), V.pick("n", 4, 5, 6)
    spin = lambda t, i: rpm * 6 * t + 360 * i / n                                                                  # noqa: E731
    A = [P("cyl", (.10, .34, .01), (0, 0, z), (90, 0, 0), V.metal, mu=.5, move=lambda t: ((0, 0, z), (90, spin(t, 0), 0)))]
    A += [P("box", (.19, .32, .018, .006), (0, 0, z), mat=V.stone, mu=.5, move=lambda t, i=i: ((.27 * math.cos(math.radians(spin(t, i))), 0, z - .27 * math.sin(math.radians(spin(t, i)))), (0, spin(t, i), 0))) for i in range(n)]
    return A + [P("box", (.05, .025, .36, .01), (0, s * .39, .36), mat=V.metal) for s in (-1, 1)]


@place("holes", "Three Golden Rings", ("fall", "press", "strike"), top=.86, reach=.2, press=(.10, .26), height=1.7, z=.52)
def _(V):
    A = [P("holed", (.44, .44, .02, .008, R), (0, 0, z), (0, 0, 0), "glass", mu=.03) for z, R in ((.80, .29), (.54, .22), (.28, .16))]
    return A + [P("cyl", (.022, .39, .004), (sx * .40, sy * .40, .39), mat=V.metal) for sx in (-1, 1) for sy in (-1, 1)] + [P("ring", (R + .012, .014), (0, 0, z + .03), mat="gold", mu=.03) for z, R in ((.80, .29), (.54, .22), (.28, .16))]


@place("fence", "a Steel Fence", ("shot",), stand="table", wide=True)
def _(V):
    g = V.num("g", .15, .19)
    return [P("cyl", (.022, .52, .008), (0, (i - 3) * g, .52), mat=V.metal, mu=.1) for i in range(7)] + [P("box", (.035, 3 * g + .05, .03, .01), (0, 0, z), mat=V.stone) for z in (.03, 1.05)]


@place("slit", "a Narrow Gap", ("shot",), stand="table", wide=True)
def _(V):
    g = V.num("g", .13, .17)
    return [P("box", (.12, .22, .50, .03), (0, s * (.22 + g), .50), mat=V.stone, mu=.1) for s in (-1, 1)] + [P("ring", (.05, .02), (0, s * (.22 + g), 1.02), mat=V.metal) for s in (-1, 1)]


@place("wedge", "a Marble Ramp", ("shot",), stand="table", wide=True)
def _(V):
    n = 7
    return [P("box", (.075, .34, .5 * (.05 + .55 * (i / n) ** 1.5), .006), (-.45 + i * .14, 0, .5 * (.05 + .55 * (i / n) ** 1.5)), mat=V.stone if i % 2 else V.metal, mu=.05) for i in range(n)]


@place("steps", "a Stepped Pyramid", ("fall", "spin"), top=.72, turning="a Spinning Pyramid")
def _(V):
    n = V.pick("n", 4, 5)
    return [P("box", (.60 - .46 * i / (n - 1), .60 - .46 * i / (n - 1), .34 / n, .012), (0, 0, .68 / n * (i + .5)), mat=V.stone if i % 2 == 0 else V.metal, mu=.3) for i in range(n)]


@place("tower", "Three Glass Cups", top=1.30, reach=.10, round_=True, height=2.2, z=.70)
def _(V):
    A = []
    for z, R in ((.10, .60), (.52, .42), (.90, .25)):
        A += [P("funnel", (R * .45, R, .11, .014), (0, 0, z + .11), mat="glass", mu=.1), P("cyl", (R * .47, .012, .004), (0, 0, z), mat=V.metal, mu=.1), P("ring", (R, .012), (0, 0, z + .22), mat="gold", mu=.1)]
    return A + [P("cyl", (.05, .45, .01), (0, 0, .45), mat=V.stone)]


@place("jar", "a Glass Jar", top=1.02, reach=.22, round_=True, height=2.1, z=.62)
def _(V):
    R = V.num("R", .32, .38)
    return [P("funnel", (R, R, .42, .016), (0, 0, .50), mat="glass", mu=.05), P("cyl", (R + .04, .035, .012), (0, 0, .035), mat=V.metal, mu=.3), P("ring", (R, .024), (0, 0, .93), mat="gold", mu=.05)]


@place("bubbles", "Marble Bumps", ("fall", "press", "strike", "spin"), top=.34, press=(.42, .40), turning="Spinning Marble Bumps")
def _(V):
    n = V.pick("n", 3, 4)
    d = 1.12 / n
    return [P("box", (.60, .60, .04, .015), (0, 0, .04), mat=V.metal, mu=.3)] + [P("sphere", (d * .47,), ((i - (n - 1) / 2) * d, (j - (n - 1) / 2) * d, .10), mat=V.stone, mu=.25) for i in range(n) for j in range(n)]


@place("blades", "Steel Blades", ("fall", "press", "strike", "spin"), top=.60, press=(.42, .62), turning="Spinning Steel Blades")
def _(V):
    n = V.pick("n", 4, 5, 6)
    return [P("box", (.56, .44, .035, .012), (0, 0, .035), mat=V.stone, mu=.3)] + [P("box", (.010, .40, .25, .004), ((i - (n - 1) / 2) * .96 / n, 0, .32), mat=V.metal, mu=.08) for i in range(n)]


@place("rings", "a Tower of Rings", ("fall", "spin", "press", "strike"), top=.76, press=(.30, .84), round_=True, turning="a Spinning Ring Tower")
def _(V):
    A, z = [], 0
    for i, R in enumerate((.50, .40, .30, .20, .10)):
        A.append(P("ring", (R, .078), (0, 0, z + .078), mat=V.stone if i % 2 == 0 else V.metal, mu=.25))
        z += .142
    return A


@place("mixer", "a Glass Mixer", top=1.02, reach=.22, round_=True, height=2.1, z=.62)
def _(V):
    R, rpm, n = .42, V.num("rpm", 45, 75), V.pick("n", 2, 3)
    A = [P("funnel", (R, R + .05, .42, .016), (0, 0, .50), mat="glass", mu=.05), P("cyl", (R + .04, .035, .012), (0, 0, .035), mat=V.stone, mu=.2), P("ring", (R + .05, .024), (0, 0, .93), mat=V.metal, mu=.05)]
    A += [P("cyl", (.045, .30, .01), (0, 0, .36), mat=V.metal, mu=.2)]
    return A + [P("capsule", (.030, .30), (0, 0, z), (0, 90, 0), V.metal, mu=.15, move=lambda t, z=z, i=i: ((0, 0, z), (0, 90, rpm * 6 * t + 180 * i / n))) for i, z in enumerate((.17, .40, .62)[:n])]


@place("pistons", "Moving Pistons", top=.74, reach=.24)
def _(V):
    f, d = V.num("f", .7, 1.0), .245

    def go(i, j):
        return lambda t: (((i - 1) * d, (j - 1) * d, .28 + .13 * math.sin(2 * math.pi * f * t + 2.1 * i + 1.3 * j)), (0, 0, 0))
    return [P("box", (.115, .115, .28, .015), ((i - 1) * d, (j - 1) * d, .28), mat=V.stone if (i + j) % 2 else V.metal, mu=.3, move=go(i, j)) for i in range(3) for j in range(3)]


@place("hammers", "Two Swinging Hammers", top=1.10, reach=.12, height=2.2, z=.70, wide=True)
def _(V):
    f, H, A = V.num("f", .55, .75), 1.50, []
    for s, z in ((1, .80), (-1, .42)):
        def at(t, r, s=s):
            a = math.radians(48) * math.cos(2 * math.pi * f * t) * s
            return (r * math.sin(a), 0, H - r * math.cos(a)), (0, -math.degrees(a), 0)
        A += [P("cyl", (.13, .15, .02), (0, 0, z), mat=V.metal, mu=.2, move=lambda t, z=z, at=at: ((lambda q: (q[0], (0, q[1][1] + 90, 0)))(at(t, H - z)))), P("cyl", (.016, (H - z) / 2, .003), (0, 0, z), mat="steel", move=lambda t, z=z, at=at: at(t, (H - z) / 2))]
    return A + [P("cyl", (.03, .42, .006), (0, 0, H), (90, 0, 0), V.stone)] + [P("box", (.035, .035, .76, .01), (0, s * .42, .76), mat=V.stone) for s in (-1, 1)]


@place("tilt", "a Tilting Plate", top=.70, reach=.26)
def _(V):
    a, f = V.num("a", 16, 24), V.num("f", .35, .5)
    return [P("cyl", (.52, .025, .01), (0, 0, .62), mat=V.metal, mu=.25, move=lambda t: ((0, 0, .62), (0, a * math.sin(2 * math.pi * f * t), 0))), P("sphere", (.10,), (0, 0, .50), mat="gold"), P("cone", (.24, .06, .21), (0, 0, .21), mat=V.stone)]


# ---------------------------------------------------------------- things
SOFT4, N_BALLS, HAIRS = [0, 30, 65, 100], [10, 60, 200, 500], [30, 300, 3000]
# thing: (name in a title, levels when it only falls, label, kind)
THINGS = {
    "jelly": ("Jelly", SOFT4, "Softness {k}%", "soft"), "rod": ("a Soft Rod", SOFT4, "Softness {k}%", "soft"), "sheet": ("a Soft Blanket", [25, 50, 75, 100], "Softness {k}%", "soft"),
    "glass": ("Glass", [.1, .4, 1, 2.2], "Drop {k} m", "height"), "balls": ("Steel Balls", N_BALLS, "{k:,} Balls", "balls"), "cubes": ("Tiny Cubes", [8, 64, 216, 512], "{k:,} Cubes", "cubes"),
    "brush": ("a Brush Ball", HAIRS, "{k:,} Brushes", "hair"), "paint": ("Liquid Paint", [0, 30, 60, 95], "Thickness {k}%", "liquid"), "stack": ("Jelly Balls", [1, 3, 6, 10], "{k} Jellies", "balls"),
    "water": ("Clear Water", [20, 80, 240], "{k} Liters", "liquid"), "lava": ("Hot Lava", [95, 55, 10], "Thickness {k}%", "liquid")}
# action: levels, label, kind, things it is made for
ACTIONS = {
    "press": (None, None, None, ("jelly", "rod", "brush")),
    "strike": ([1, 10, 50, 300], "{k} kg", "weight", ("jelly", "sheet", "cubes", "balls")),
    "spin": ([20, 60, 120, 260], "{k} RPM", "speed", ("jelly", "rod", "balls", "cubes", "brush", "paint", "water", "lava")),
    "shake": ([1, 2, 4, 8], "{k} Shakes/s", "speed", ("balls", "cubes", "paint", "water")),
    "shot": ([3, 6, 10, 15], "{k} m/s", "speed", ("jelly", "glass", "balls", "cubes", "brush", "stack", "rod"))}
# looked at and found weak: too little happens, or it leaves the picture
BAD = {tuple(x.split(".")) for x in """fall.columns.stack fall.spikes.stack fall.hoop.stack fall.ring.stack fall.discs.stack fall.cone.stack fall.log.stack fall.spheres.stack fall.dome.stack fall.hoop.cubes fall.stairs.brush fall.stairs.paint
fall.wheel.brush fall.wheel.rod fall.zigzag.brush fall.zigzag.jelly fall.zigzag.rod fall.zigzag.sheet fall.tower.jelly fall.tower.rod fall.tower.sheet fall.tower.brush fall.hammers.brush fall.jar.sheet fall.mixer.sheet
press.holes.brush press.holes.rod press.hoop.jelly press.hoop.brush press.hoop.rod press.funnel.brush press.funnel.rod press.funnel.jelly press.discs.brush press.discs.jelly press.dome.brush press.dome.rod press.log.brush press.log.rod press.pair.brush press.ring.brush
press.ring.jelly press.spheres.brush press.columns.brush press.bowl.rod press.rings.brush press.bubbles.brush press.blades.brush
strike.columns.balls strike.columns.cubes strike.columns.jelly strike.spheres.balls strike.spheres.cubes strike.spheres.jelly strike.pair.balls strike.pair.cubes strike.log.balls strike.hoop.jelly strike.discs.jelly strike.bars.balls strike.spikes.balls strike.holes.balls
strike.rings.balls strike.rings.cubes strike.rings.jelly strike.bubbles.balls strike.blades.balls shake.columns.balls shake.columns.cubes shot.ring.rod shot.ring.jelly shot.ring.cubes shot.ring.stack shot.ring.brush shot.log.jelly shot.log.stack shot.pair.rod shot.fence.rod shot.wedge.stack shot.wedge.brush shot.log.brush shot.slit.rod""".split()}


DISH = {"dome", "log", "spheres", "ring", "cone", "discs", "pair", "columns", "steps", "rings", "bars", "wheel", "pistons", "tilt", "bubbles"}


def crowd(n, r, reach, x, y, z):
    """n places in round layers above (x, y, z)"""
    g = np.arange(-reach, reach + 1e-6, 2.1 * r)
    L = [(a, b) for a in g for b in g if math.hypot(a, b) <= reach] or [(0, 0)]
    q = [(x + a, y + b, z + r + 2.1 * r * i) for i in range(n // len(L) + 1) for a, b in L][:n]
    return np.array(q) + np.random.default_rng(3).normal(0, .0015, (n, 3))


def add(V, w, thing, k, at, reach, soft=None):
    """puts the thing with its lowest point at `at` into the world -> faces, picture facts"""
    x, y, z = at
    s = 50 if soft is None else soft
    clear = "jelly:" if V.pick("clear", True, True, False) else ""
    k_ = s and round(6 + .66 * s)
    if thing in ("jelly", "glass"):
        shape = V.pick("shape", "Ball", "Cube", "Ring", "Capsule", "Star") if thing == "jelly" else V.pick("shape", "Ball", "Cube", "Ring")
        rot = (90, 0, 0) if shape in ("Ring", "Star") else (0, 0, 0)
        b, sp = form(shape, V.num("size", .27, .31))
        low = -float((np.asarray(b["v"]) @ euler(*rot).T)[:, 2].min())
        if thing == "glass":
            return LH.soft_or_glass(w, b, sp * .96, 0, (x, y, z + low), "jelly:" + V.colour, rot=rot, breaks=1.6, pieces=110), {}
        return LH.soft_or_glass(w, b, sp, k_, (x, y, z + low), clear + V.colour, rot=rot, breaks=.8, pieces=100), {}
    if thing == "rod":
        b, up = S.capsule(.085, .34, 34), V.pick("up", 0, 1)
        return LH.soft_or_glass(w, b, .040, k_, (x, y, z + (.43 if up else .09)), clear + V.colour, rot=(0, 0, 0) if up else (0, 90, 0), breaks=.8, pieces=60), {}
    if thing == "sheet":
        b = S.block(.40, .40, .035, .015, 24)
        return LH.soft_or_glass(w, b, .046, k_, (x, y, z + .04), clear + V.colour, rot=(0, 0, V.pick("turn", 0, 45))), {}
    if thing == "stack":
        b, sp = form(V.pick("one", "Ball", "Cube"), .145)
        f, d = [], min(reach, .15)
        for i in range(k):
            w.add_body(b["inside"], b["size"], sp * 1.1, 42, b["v"], b["n"], (x + (d if i % 2 else -d) * .7, y + (d if i // 2 % 2 else -d) * .7, z + .15 + (i // 2) * .32), (9 * i, 7 * i, 30 * i), mat=clear + V.colour)
            f.append(b["f"])
        return f, {}
    if thing == "balls":
        r = V.num("r", .034, .042)
        w.add_balls(crowd(k, r, reach, x, y, z), r, bounce=.25)
        return [], dict(balls=dict(r=r, mats=["metal:" + V.colour]))
    if thing == "cubes":
        h = V.num("h", .036, .044)
        w.add_many((h,) * 3, crowd(k, h * 1.08, reach, x, y, z), weight=.05, mats=[V.colour, V.pick("second", "gold", "marble", V.colour)])
        return [], {}
    if thing == "brush":
        b = S.ball(.17, 40)
        i = w.add_body(b["inside"], b["size"], .056, 0, b["v"], b["n"], (x + .05, y - .02, z + .30), mat=V.pick("skin", V.colour, "gold", "chrome"))
        w.add_hair(i, *S.spots(b, k), V.num("hair", .17, .24), stiff=.11, back=.016 * min(1, (500 / k) ** .5), damp=4)
        return [b["f"]], dict(hair=dict(r=.0065 if k <= 100 else .0042 if k <= 1500 else .003, mat="hair:" + V.colour))
    raise KeyError(thing)


def turned(q, a):
    """a solid of the place that turns with it: a(t) = degrees around the middle"""
    p, r, m = q["pos"], q["rot"], q["move"]

    def move(t):
        P0, R0 = m(t) if m else (p, r)
        c, s = math.cos(math.radians(a(t))), math.sin(math.radians(a(t)))
        return (P0[0] * c - P0[1] * s, P0[0] * s + P0[1] * c, P0[2]), (R0[0], R0[1], R0[2] + a(t))
    return dict(q, move=move)


def shaken(q, f):
    p, r = q["pos"], q["rot"]
    A = min(.07, .24 / f)

    def move(t):
        u = max(0.0, t - .8)
        s = min(1, u / .3) * A
        return (p[0] + s * math.sin(2 * math.pi * f * u), p[1], p[2] + .6 * s * abs(math.sin(2 * math.pi * f * u))), r
    return dict(q, move=move)


def play(action, where, thing, k, V):
    L = PLACES[where]
    prims, (x, y), z = L["fn"](V), L["start"], L["top"]
    free = action in ("fall", "press")                       # the thing itself changes from round to round
    soft = k if free and thing in ("jelly", "rod", "sheet") else 45
    num = k if free and thing in ("balls", "cubes", "stack", "brush") else {"balls": 160, "cubes": 125, "stack": 4, "brush": 1200}.get(thing)
    gap, force, extra, T = .10, None, [], 3.4
    stand = L["stand"] or (V.q["stand"] if not (action == "shot" or L["wide"]) else "table")
    if V.q["stand"] == "floor" and thing not in ("paint", "water", "lava"):
        stand = "floor"
    if action == "shot" and where == "pair":                 # side by side as seen from the barrel: a gap to go through
        prims = [dict(q, pos=(q["pos"][1], q["pos"][0], q["pos"][2])) for q in prims]
    if action == "spin":
        a = lambda t: k * 6 * (t * t / 2.4 if t < 1.2 else t - .6)                                                 # noqa: E731
        prims = [turned(q, a) for q in prims] + [P("cyl", (.30, .012, .004), (0, 0, .012), mat=V.metal, mu=.3)]
    if action == "shake":
        prims = [shaken(q, k) for q in prims]
        T = 3.6
    if action == "press":
        r, low = L["press"]
        zt = lambda t: 1.95 - (1.95 - low) * ease(t, .7, 1.7) + (1.95 - low) * ease(t, 2.3, 3.0)                    # noqa: E731
        extra = [P("cyl", (r, .05, .02), (0, 0, 9), mat=V.metal, mu=.2, move=lambda t: ((0, 0, zt(t) + .05), (0, 0, 0))), P("cyl", (.035, .8, .005), (0, 0, 9), mat="steel", move=lambda t: ((0, 0, zt(t) + .9), (0, 0, 0)))]
        gap, T = .03, 3.8
    if action == "shot":
        x, z, stand = -1.12, .40, "table" if stand != "floor" else "floor"
        extra = [P("funnel", (.33, .33, .22, .03), (-1.12, 0, z + .28), (0, 90, 0), V.stone, mu=.02), P("box", (.18, .20, (z - .08) / 2, .02), (-1.12, 0, (z - .08) / 2), mat=V.metal), P("box", (.05, .52, .52, .02), (1.18, 0, .52), mat=V.stone, mu=.5), P("box", (1.15, .015, .05, .006), (0, -.56, .05), mat=V.metal), P("box", (1.15, .015, .05, .006), (0, .56, .05), mat=V.metal)]
        gap, T = 0, 3.0
        num = {"balls": 80, "cubes": 64, "stack": 3, "brush": 1200}.get(thing)
    if action == "strike":
        gap = .02
    if where in DISH and action != "shot" and thing in ("jelly", "rod", "brush", "stack", "glass"):
        extra = extra + [P("funnel", (.66, .90, .10, .016), (0, 0, .10), mat="glass", mu=.35), P("ring", (.90, .016), (0, 0, .20), mat=V.metal, mu=.3)]
        stand = stand if stand in ("round", "drum", "floor") else "round"
    w = world(V, prims + extra, sub=28, kind=stand)
    if thing in ("paint", "water", "lava"):
        d = .021
        n = .24 if L["reach"] > .13 else .20
        h = 1.5 if thing != "water" else 1.3 * (k / 240 if action == "fall" else .8)
        c = V.pick("paint", "metal:" + V.colour, "metal:" + V.colour, "gold") if thing == "paint" else "jelly:water" if thing == "water" else "lava"
        thick = 0 if thing == "water" else k if action == "fall" else 45 if thing == "paint" else 55
        return Shot(w, [], dict(fluid=dict(d=d, mat=c)), T=3.6, fluid=(LG.U.block((n, n, h), d, (x, y, z + .25 + h / 2)), d, thick, -1.0), goal=spread)
    at = (x, y, z + (k if thing == "glass" and action == "fall" else gap))
    if action == "shot" and thing in ("balls", "cubes"):
        at = (x, y, .50)
    faces, pic = add(V, w, thing, num if num is not None else k, at, .20 if action == "shot" else L["reach"], soft)
    n0 = len(w.x)
    if action == "strike":
        r = {1: .09, 10: .13, 50: .17, 300: .22}[k]
        top = float(w.x[:, 2].max()) + r + .45
        faces = faces + steel(w, r, (.01, .01, top), {1: .04, 10: .35, 50: 1.8, 300: 10}[k], "gold" if V.metal == "chrome" else "chrome")
    if action == "shot":
        def force(w, t, dt):
            if t <= .30:
                w.v[:] = 0
                if t + dt > .30:
                    w.v[:] = (k, 0, 0 if k > 5 else 1.4)
    elif action == "strike":
        def force(w, t, dt):
            if t < .85:
                w.v[n0:] = 0
    elif L["push"]:
        def force(w, t, dt):
            if .10 < t < .14:
                w.v[:, 0] = np.maximum(w.v[:, 0], L["push"])
    return Shot(w, faces, pic, T=T, goal=spread, force=force)


def title(action, where, thing):
    W, A = PLACES[where], THINGS[thing][0]
    first = {"soft": lambda q: "Glass to Jelly" if q[0] == 0 else "Firm to Soft", "height": lambda q: "Low to High", "hair": lambda q: f"{q[0]:,} to {q[-1]:,} Brushes", "liquid": lambda q: "Thin to Thick",
             "balls": lambda q: f"{q[0]:,} to {q[-1]:,}" + (" Jellies" if thing == "stack" else " Balls"), "cubes": lambda q: f"{q[0]:,} to {q[-1]:,} Cubes"}

    def name(L):
        kind = THINGS[thing][3]
        if action == "strike":
            return f"{L[0]} kg to {L[-1]} kg: Steel Ball vs {A[2:] if A.startswith('a ') else A} on {W['words']}"
        if action in ("spin", "shake", "shot"):
            w = W["turning"] if action == "spin" else ("Shaking " + (W["words"][2:] if W["words"].startswith("a ") else W["words"])) if action == "shake" else W["words"]
            return f"Slow to Fast: {A[0].upper() + A[1:]} vs {w}"
        if action == "fall" and thing in ("water", "lava"):
            return f"{L[0]} to {L[-1]} Liters: Clear Water vs {W['words']}" if thing == "water" else f"Thick to Thin: Hot Lava vs {W['words']}"
        w = W["words"] if action == "fall" else f"a Press on {W['words']}"
        lead = "" if thing in ("balls", "cubes", "stack", "brush") else (A[2:] if A.startswith("a ") else A) + " vs "
        return f"{first[kind](L)}: {lead}{w[0].upper() + w[1:] if not lead else w}"
    return name


WIDE, ROUND, NAMES = set(), set(), []
for _w, _L in PLACES.items():
    for _a in _L["on"]:
        for _t in (list(THINGS) if _a == "fall" else ACTIONS[_a][3]):
            if (_a, _w, _t) in BAD or _t in ("water", "lava") and (_a, _w, "paint") in BAD:
                continue
            _n = f"{_a}.{_w}.{_t}"
            _lv, _lb, _kd = (THINGS[_t][1:]) if _a in ("fall", "press") else ACTIONS[_a][:3]
            LG.ALL[_n] = dict(fn=lambda k, V, a=_a, w=_w, t=_t: play(a, w, t, k, V), words=_L["words"], group=_w, kind=_kd, levels=_lv, label=_lb, variants=9,
                              cam=dict(height=_L["height"], at=(0, 0, _L["z"])), title=title(_a, _w, _t), blend=(_a, _w, _t))
            NAMES.append(_n)
            if _L["wide"] or _a == "shot":
                WIDE.add(_n)
            if _L["round"]:
                ROUND.add(_n)
try:
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "lab_blend.json"), encoding="utf-8") as _f:
        GOOD = {n: v for n, v in json.load(_f)["good"].items() if n in NAMES}       # looked at and found good -> the variant that was looked at
except FileNotFoundError:
    GOOD = {}
