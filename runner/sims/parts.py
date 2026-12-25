"""The machines of the 2D scene library (world.py): 44 machines made of lines and outlines that move.

Every machine: f(t, k) -> [(points, closed), ...]; t = seconds, k = speed or size of the round (1 = normal).
It stands in a row of its own: x from -300 to 300, y from -90 to 90 (y points down). The number of points never changes."""
import math

import numpy as np

TAU = 2 * math.pi
S, C = math.sin, math.cos
MACHINES = {}


def machine(name, words):
    def deco(fn):
        MACHINES[name] = (fn, words)
        return fn
    return deco


def turn(p, a, at=(0, 0)):
    p = np.asarray(p, float)
    c, s = C(a), S(a)
    return p @ np.array([[c, s], [-s, c]]) + at


def ngon(n, r, a=0.0, at=(0, 0)):
    q = a + np.arange(n) * TAU / n
    return np.stack([np.cos(q), np.sin(q)], 1) * r + at


def box(w, h, at=(0, 0), a=0.0):
    return turn([(-w, -h), (w, -h), (w, h), (-w, h)], a, at)


def star(n, r0, r1, a=0.0, at=(0, 0)):
    q = a + np.arange(2 * n) * math.pi / n
    return np.stack([np.cos(q), np.sin(q)], 1) * np.where(np.arange(2 * n) % 2, r0, r1)[:, None] + at


def cog(n, r, h, a, at):
    q = a + (np.arange(4 * n) + np.tile([-.1, .1, -.1, .1], n)) * TAU / (4 * n)
    return np.stack([np.cos(q), np.sin(q)], 1) * np.tile([r, r, r + h, r + h], n)[:, None] + at


def arms(n, r, a, at=(0, 0), r0=0):
    return [(np.stack([ngon(n, r0, a, at)[i], ngon(n, r, a, at)[i]]), False) for i in range(n)]


def beat(t, f, sharp=2):
    """0..1: rests, then a quick stroke, f times a second"""
    return max(0.0, S(TAU * f * t)) ** sharp


@machine("wheel", "a paddle wheel")
def _(t, k):
    return arms(6, 95, 1.6 * k * t) + [(ngon(8, 22, 1.6 * k * t), True)]


@machine("twowheels", "two paddle wheels")
def _(t, k):
    return arms(4, 82, 2 * k * t, (-95, 0)) + arms(4, 82, -2 * k * t + .78, (95, 0))


@machine("gears", "two giant gears")
def _(t, k):
    return [(cog(9, 78, 22, .9 * k * t, (-106, 0)), True), (cog(9, 78, 22, -.9 * k * t + .35, (106, 0)), True)]


@machine("biggear", "a giant gear")
def _(t, k):
    return [(cog(12, 78, 20, 1.1 * k * t, (0, 0)), True), (ngon(10, 34, 1.1 * k * t), True)]


@machine("star", "a spinning star")
def _(t, k):
    return [(star(5, 42, 98, 1.5 * k * t), True)]


@machine("stars", "three spinning stars")
def _(t, k):
    return [(star(4, 24, 66, (1 if i % 2 else -1) * 2 * k * t, (150 * (i - 1), 0)), True) for i in range(3)]


@machine("pegs", "a wall of pegs")
def _(t, k):
    return [(ngon(6, 11, 0, (x * 62 + 31 * (y % 2), (y - 1) * 62)), True) for y in range(3) for x in range(-4, 5) if abs(x * 62 + 31 * (y % 2)) < 285]


@machine("dancepegs", "dancing pegs")
def _(t, k):
    return [(ngon(6, 13, 0, (x * 74 + 45 * S(2.2 * k * t + y * 2), (y - 1) * 66)), True) for y in range(3) for x in range(-3, 4)]


@machine("funnel", "a narrow funnel")
def _(t, k):
    return [([(-300, -85), (-34, 60), (-34, 88)], False), ([(300, -85), (34, 60), (34, 88)], False)]


@machine("swingfunnel", "a swinging funnel")
def _(t, k):
    a, x = .32 * S(1.6 * k * t), 90 * S(1.6 * k * t)
    return [(turn([(s * 200, -80), (s * 34, 50), (s * 34, 85)], a, (x, 0)), False) for s in (-1, 1)]


@machine("zigzag", "zigzag slides")
def _(t, k):
    return [([(-250, -95), (60, 5)], False), ([(250, -10), (-60, 90)], False)]


@machine("seesaw", "a seesaw")
def _(t, k):
    return [(box(235, 7, (0, -10), .42 * S(1.5 * k * t)), True), ([(-30, 80), (0, 0), (30, 80)], True)]


@machine("twoseesaws", "two seesaws")
def _(t, k):
    return [(box(122, 6, (s * 140, 0), s * .5 * S(2 * k * t)), True) for s in (-1, 1)]


@machine("trapdoor", "a trap door")
def _(t, k):
    a = 1.25 * beat(t - .8, .3 * k, 1) if t > .8 else 0
    return [(turn([(0, 0), (s * -205, 0)], s * -a, (s * 210, -20)), False) for s in (-1, 1)] + [([(s * 210, -70), (s * 210, 40)], False) for s in (-1, 1)]


@machine("pistons", "six pistons")
def _(t, k):
    return [(box(34, 48, (-200 + 80 * i, 25 + 42 * S(2.6 * k * t + i * 1.9))), True) for i in range(6)]


@machine("wave", "a moving wave")
def _(t, k):
    x = np.linspace(-240, 240, 25)
    return [(np.stack([x, 42 * np.sin(x / 48 - 2.6 * k * t)], 1), False)]


@machine("rollers", "spinning rollers")
def _(t, k):
    return [(ngon(8, 30, (1 if i < 3 else -1) * 3 * k * t, (-200 + 80 * i, 0)), True) for i in range(6)]


@machine("twodrums", "two big rollers")
def _(t, k):
    return [(ngon(16, 88, s * -1.6 * k * t, (s * 112, 0)), True) for s in (-1, 1)] + [(np.array([ngon(16, 88, s * -1.6 * k * t, (s * 112, 0))[i], (s * 112, 0)]), False) for s in (-1, 1) for i in (0, 8)]


@machine("spikes", "a bed of spikes")
def _(t, k):
    return [([(-250 + 84 * i - 24, 80), (-250 + 84 * i, -60), (-250 + 84 * i + 24, 80)], True) for i in range(7)]


@machine("jumpspikes", "jumping spikes")
def _(t, k):
    return [([(-240 + 80 * i - 22, 85), (-240 + 80 * i, 10 - 85 * beat(t + i * .37, .7 * k)), (-240 + 80 * i + 22, 85)], True) for i in range(7)]


@machine("sweeper", "a sweeping wall")
def _(t, k):
    x = 190 * S(1.7 * k * t)
    return [([(-215, 60), (215, 60)], False), ([(x, -80), (x, 48)], False)]


@machine("sieve", "a shaking sieve")
def _(t, k):
    x = 24 * S(9 * k * t)
    return [([(-190 + 66 * i + x, 10), (-154 + 66 * i + x, 10)], False) for i in range(6)] + [([(s * 215 + x, -70), (s * 215 + x, 20)], False) for s in (-1, 1)]


@machine("bowl", "a tipping bowl")
def _(t, k):
    q = np.linspace(.1, math.pi - .1, 13)
    return [(turn(np.stack([np.cos(q) * 125, np.sin(q) * 95 - 40], 1), 1.5 * S(.9 * k * t) ** 3), False)]


@machine("twobowls", "two tipping bowls")
def _(t, k):
    q = np.linspace(.1, math.pi - .1, 9)
    return [(turn(np.stack([np.cos(q) * 82, np.sin(q) * 74 - 35], 1), s * 1.7 * S(1.1 * k * t) ** 3, (s * 100, 0)), False) for s in (-1, 1)]


@machine("pendulum", "a wrecking ball")
def _(t, k):
    a = 1.05 * C(2 * k * t)
    p = (225 * S(a), -170 + 225 * C(a))
    return [(ngon(12, 46, 0, p), True), ([(0, -170), (p[0] * .8, -170 + 225 * C(a) * .8)], False)]


@machine("pendulums", "swinging hammers")
def _(t, k):
    out = []
    for i in range(3):
        a = .75 * S(2.3 * k * t + i * 2.1)
        out += [(box(34, 22, (150 * (i - 1) + 150 * S(a), -95 + 150 * C(a)), -a), True), ([(150 * (i - 1), -95), (150 * (i - 1) + 126 * S(a), -95 + 126 * C(a))], False)]
    return out


@machine("spinners", "five spinning crosses")
def _(t, k):
    return [q for i in range(5) for q in arms(4, 46, (1 if i % 2 else -1) * 2.6 * k * t, (-210 + 105 * i, 24 if i % 2 else -24))]


@machine("ferris", "a wheel of buckets")
def _(t, k):
    return [(np.array([(-24, -20), (-20, 16), (20, 16), (24, -20)], float) + ngon(6, 80, 1.1 * k * t)[i] * (1.7, .85), False) for i in range(6)]


@machine("gate", "a sliding gate")
def _(t, k):
    g = 14 + 75 * (.5 - .5 * C(1.8 * k * t))
    return [(box(100, 13, (s * (g + 100), -10)), True) for s in (-1, 1)] + [(box(100, 13, (s * (100 + 103 - g), 55)), True) for s in (-1, 1)]


@machine("clapper", "clapping walls")
def _(t, k):
    g = 24 + 60 * (.5 + .5 * C(3 * k * t))
    return [(box(20, 80, (s * (g + 20), 0), s * .12), True) for s in (-1, 1)] + [([(s * 300, -88), (s * 175, -40)], False) for s in (-1, 1)]


@machine("spiral", "a spinning spiral")
def _(t, k):
    q = np.linspace(0, 2.4 * TAU, 34)
    return [(turn(np.stack([np.cos(q), np.sin(q)], 1) * (10 + 85 * q / q[-1])[:, None], 2 * k * t), False)]


@machine("cage", "a turning cage")
def _(t, k):
    q = np.linspace(.42, TAU - .42, 20) - math.pi / 2
    return [(turn(np.stack([np.cos(q), np.sin(q)], 1) * 95, 1.3 * k * t), False), (ngon(3, 26, -2 * k * t), True)]


@machine("doublecage", "two rings with a hole")
def _(t, k):
    q = np.linspace(.45, TAU - .45, 20) - math.pi / 2
    r = np.linspace(.75, TAU - .75, 12) - math.pi / 2
    return [(turn(np.stack([np.cos(q), np.sin(q)], 1) * 98, 1.2 * k * t), False), (turn(np.stack([np.cos(r), np.sin(r)], 1) * 50, -1.8 * k * t), False)]


@machine("scissors", "giant scissors")
def _(t, k):
    a = .16 + .5 * (.5 + .5 * C(2.6 * k * t))
    return [(turn([(0, 10), (0, -175), (s * 16, -20)], s * a, (0, 70)), True) for s in (-1, 1)] + [(ngon(8, 18, 0, (s * 24, 86)), True) for s in (-1, 1)]


@machine("flippers", "pinball flippers")
def _(t, k):
    a = .38 - .95 * beat(t, .55 * k)
    return [(turn([(0, -12), (s * -165, -5), (s * -165, 5), (0, 12)], s * -a, (s * 205, 0)), True) for s in (-1, 1)] + [([(s * 300, -60), (s * 210, -12)], False) for s in (-1, 1)]


@machine("steps", "moving stairs")
def _(t, k):
    return [(box(46, 10, (-245 + 98 * i, -60 + 28 * i + 26 * S(2.4 * k * t + i * math.pi))), True) for i in range(6)]


@machine("comb", "a giant comb")
def _(t, k):
    x = 40 * S(1.3 * k * t)
    return [([(-240 + 48 * i + x, -70 + 16 * (i % 2)), (-240 + 48 * i + x, 70)], False) for i in range(11)]


@machine("bumpers", "breathing bubbles")
def _(t, k):
    return [(ngon(12, 27 + 15 * S(2.4 * k * t + i * 2), 0, (-216 + 108 * i, 26 * (-1) ** i)), True) for i in range(5)]


@machine("triangle", "a spinning triangle")
def _(t, k):
    return [(ngon(3, 112, 1.2 * k * t), True)]


@machine("cubes", "two spinning cubes")
def _(t, k):
    return [(ngon(4, 80, s * 1.4 * k * t, (s * 96, 0)), True) for s in (-1, 1)]


@machine("arrows", "sliding arrows")
def _(t, k):
    return [(np.array([(-40, 26), (0, -20), (40, 26)], float) + (-198 + 132 * i + (-1) ** r * 60 * S(1.6 * k * t), -42 + 88 * r), False) for r in range(2) for i in range(4)]


@machine("jaws", "steel jaws")
def _(t, k):
    g = 12 + 68 * (.5 + .5 * C(2.1 * k * t))
    z = np.array([(150, -85), (30, -85), (0, -57), (30, -28), (0, 0), (30, 28), (0, 57), (30, 85), (150, 85)], float)
    return [(z * (s, 1) + (s * g, 0), True) for s in (-1, 1)]


@machine("fan", "a giant fan")
def _(t, k):
    q = np.linspace(0, 1, 7)
    b = np.stack([q * 112, 46 * np.sin(q * 2.6)], 1)
    return [(turn(b, 1.9 * k * t + i * TAU / 3), False) for i in range(3)] + [(ngon(8, 18, 0), True)]


@machine("blinds", "turning blinds")
def _(t, k):
    return [(turn([(-40, 0), (40, 0)], (1 if i % 2 else -1) * 1.1 * k * t, (-225 + 90 * i, 0)), False) for i in range(6)]


@machine("catapult", "a catapult")
def _(t, k):
    a = .25 - 1.5 * beat(t, .45 * k, 4)
    return [(turn([(0, 0), (225, 0), (232, -36)], a, (-130, 40)), False), ([(-160, 85), (-130, 40), (-100, 85)], True), ([(-300, -40), (-120, 0)], False)]


@machine("lift", "a jumping floor")
def _(t, k):
    return [(box(150, 9, (0, 60 - 120 * beat(t, .6 * k, 3))), True), ([(-300, -85), (-165, 20)], False), ([(300, -85), (165, 20)], False)]


@machine("snake", "a wriggling snake")
def _(t, k):
    x = np.linspace(-1, 1, 21)
    return [(np.stack([x * 215 + 20 * S(k * t), 50 * np.sin(x * 5 + 3 * k * t) * (1.2 - abs(x))], 1), False)]
