"""Rockets, spacecraft, galaxies and black holes with their measured size. Numbers: English Wikipedia articles of every object (which quote the makers, NED and the papers),
read 2027-01-01. Rockets: height of the whole rocket, mass at launch, payload to low orbit, first flight. Galaxies: diameter of the visible stars, distance.
Black holes: measured mass; the size is the event horizon that belongs to this mass when it does not spin (2 G M / c2)."""
import math

from cosmos import data as D
from cosmos import ray as R
from cosmos.things import LY, Model, add, cloud

WHITE, BLACK, STEEL, ORANGE, GREEN = (.60, .60, .595), (.035, .035, .04), (.50, .51, .54), (.62, .24, .07), (.075, .10, .055)
GREYW, RED, BLUE, COPPER, ICE = (.55, .56, .58), (.55, .05, .04), (.05, .12, .42), (.45, .24, .12), (.66, .69, .72)


def rocket(H, d, color=WHITE, up=None, cut=(), band=BLACK, fair=None, boost=None, fins=None, top="nose", nozzles=1, extra=None):
    """H = height in m, d = diameter of the core, cut = heights where the stages meet, up = colour above the first cut, fair = (diameter, length) of the nose part,
    boost = (number, length, diameter, colour[, cone]), fins = their colour"""
    m, r, z0 = Model(), d / 2, .022 * H
    up = up or color
    fd, fl = fair or (d, d * 2.0)
    e = H - fl
    levels = [z0, *cut, e]
    for i, (a, b) in enumerate(zip(levels, levels[1:])):
        m.cone((0, 0, a), (0, 0, b), r, r, color if i == 0 else up, gloss=.14)
        m.cone((0, 0, b - .009 * H), (0, 0, b + .004 * H), r * 1.012, r * 1.012, band, gloss=.1)
    m.cone((0, 0, z0), (0, 0, z0 + .018 * H), r * 1.012, r * 1.012, band)
    for i in range(1, 15):                                   # the seams of the tanks, and the long cover of the cables
        h = z0 + (e - z0) * i / 15
        c = [.72 * q + .01 for q in (color if h < levels[1] else up)]
        m.cone((0, 0, h), (0, 0, h + .0016 * H), r * 1.004, r * 1.004, c)
    for a in (-2.15, .6):
        m.stick((r * math.cos(a), r * math.sin(a), z0 + .02 * H), (r * math.cos(a), r * math.sin(a), e - .02 * H), r * .07, [.6 * q + .05 for q in up])
    f = fd / 2
    if top == "nose":                                        # the cover of the satellite
        m.cone((0, 0, e), (0, 0, e + .10 * fl), r, f, up, gloss=.14).cone((0, 0, e + .10 * fl), (0, 0, H - .55 * f * 2.2), f, f, up, gloss=.14)
        z, q = H - .55 * f * 2.2, f
        for k, w in ((.45, .80), (.75, .55), (.93, .28), (1.0, .10)):
            b = H - .55 * f * 2.2 * (1 - k)
            m.cone((0, 0, z), (0, 0, b), q, f * w, up, gloss=.14)
            z, q = b, f * w
    else:                                                    # a capsule with people, and the rescue tower
        t = .36 if top == "tower" else 0
        a = e + fl * (1 - t) * .45
        b = e + fl * (1 - t)
        m.cone((0, 0, e), (0, 0, a), r, f, GREYW, gloss=.3).cone((0, 0, a), (0, 0, b), f, f * .32, BLACK if top == "tower" else up, gloss=.25)
        if t:
            m.cone((0, 0, b), (0, 0, H - .03 * fl), f * .11, f * .11, RED).cone((0, 0, H - .03 * fl), (0, 0, H), f * .11, .01, RED)
    for i in range(nozzles):
        w = 0 if nozzles == 1 else r * .58
        a = 2 * math.pi * i / max(1, nozzles) + .5
        m.cone((w * math.cos(a), w * math.sin(a), 0), (w * math.cos(a), w * math.sin(a), z0), r * (.55 if nozzles == 1 else .30), r * .16, (.10, .10, .11), gloss=.3)
    if boost:
        n, bl, bd, bc = boost[:4]
        cone = len(boost) > 4
        for i in range(n):
            a = 2 * math.pi * i / n + (0 if n == 2 else math.pi / 4)
            b = bd / 2
            x, y = math.cos(a) * (r + b * 1.04), math.sin(a) * (r + b * 1.04)
            if cone:                                         # the carrots of the Soyuz family
                u, v = math.cos(a) * r * 1.05, math.sin(a) * r * 1.05
                m.cone((x, y, z0), (x * .55 + u * .45, y * .55 + v * .45, bl * .62), b, b * .62, bc, gloss=.12).cone((x * .55 + u * .45, y * .55 + v * .45, bl * .62), (u, v, bl), b * .62, b * .08, bc, gloss=.12)
            else:
                m.cone((x, y, z0), (x, y, bl - 1.3 * bd), b, b, bc, gloss=.14).cone((x, y, bl - 1.3 * bd), (x, y, bl - .45 * bd), b, b * .62, bc, gloss=.14).cone((x, y, bl - .45 * bd), (x, y, bl), b * .62, b * .12, bc, gloss=.14)
                for h in (.30, .62):
                    m.cone((x, y, bl * h), (x, y, bl * h + .006 * H), b * 1.015, b * 1.015, band)
            m.cone((x, y, 0), (x, y, z0), b * .62, b * .3, (.10, .10, .11), gloss=.3)
    if fins:
        for i in range(4):
            a = math.pi / 2 * i + .4
            x, y = math.cos(a), math.sin(a)
            for k in range(5):
                h = z0 + (.012 + .022 * k) * H
                m.stick((x * r, y * r, h), (x * r * (2.1 - .22 * k), y * r * (2.1 - .22 * k), h), .010 * H, fins)
    if extra:
        extra(m, H, r)
    return m.fit(tall=True)


def falcon(m, H, r, x=0.0):
    for i in range(4):
        a = math.pi / 2 * i + .5
        c, s = math.cos(a), math.sin(a)
        m.stick((x + c * r, s * r, .03 * H), (x + c * r * 1.04, s * r * 1.04, .16 * H), .55, BLACK)      # folded legs
        m.box((x + c * r * 1.12 - .5, s * r * 1.12 - .5, .575 * H), (x + c * r * 1.12 + .5, s * r * 1.12 + .5, .60 * H), (.28, .28, .30), gloss=.3)


def orbiter(m, x0, z0, k=1.0, back=-1):
    """the space plane, 37.2 m long, standing on its tail; its belly looks to +y, its back to -y"""
    p = lambda x, y, z: (x0 + x * k, y * k, z0 + z * k)                                                        # noqa: E731
    w, t = (.62, .62, .615), (.04, .04, .05)
    m.cone(p(0, 0, 3), p(0, 0, 26), 2.7 * k, 2.7 * k, w, gloss=.1).cone(p(0, 0, 26), p(0, .5, 33), 2.7 * k, 2.1 * k, w, gloss=.1).cone(p(0, .5, 33), p(0, .9, 37), 2.1 * k, .35 * k, t, gloss=.2)
    m.box(p(-1.3, -2.2, 29.5), p(1.3, -1.5, 31.2), (.02, .02, .03), gloss=.7)                                   # cockpit windows
    for i in range(27):                                      # delta wings: thin slices, and a round front edge over their steps
        h = 3.5 + i * .6
        b = 11.9 - max(0.0, h + .3 - 7.55) * .83
        m.box(p(-b, 1.6, h), p(b, 2.35, h + .605), w).box(p(-b, 2.35, h), p(b, 2.6, h + .605), t)
    for a in (-1, 1):
        m.stick(p(a * 11.75, 2.0, 7.5), p(a * 2.6, 2.0, 18.9), .42 * k, w, gloss=.1).stick(p(a * 11.75, 2.0, 3.8), p(a * 11.75, 2.0, 7.5), .42 * k, w, gloss=.1)
    m.box(p(-2.6, 1.7, 3), p(2.6, 2.9, 33), t)
    for i in range(20):                                      # tail fin
        m.box(p(-.25, -2.6 - .375 * (i + 1) - .01, 2.2 + i * .03), p(.25, -2.6 - .375 * i, 9.6 - i * .285), w)
    m.stick(p(0, -2.6, 9.4), p(0, -10.0, 3.9), .28 * k, w)
    for a in (-1, 1):
        m.cone(p(a * 2.1, -2.1, 2), p(a * 1.8, -1.9, 9), 1.3 * k, 1.0 * k, w).cone(p(a * 1.3, .4, 0), p(a * 1.3, .4, 3), 1.15 * k, .45 * k, (.12, .12, .13), gloss=.35)
    m.cone(p(0, -1.9, 0), p(0, -1.5, 3), 1.15 * k, .45 * k, (.12, .12, .13), gloss=.35)


def shuttle():
    m = Model()
    m.cone((0, 7.6, 9), (0, 7.6, 43), 4.2, 4.2, ORANGE).cone((0, 7.6, 43), (0, 7.6, 50), 4.2, 2.6, ORANGE).cone((0, 7.6, 50), (0, 7.6, 54.5), 2.6, .9, ORANGE).cone((0, 7.6, 54.5), (0, 7.6, 56), .9, .1, ORANGE)
    for a in (-1, 1):
        x = a * 6.25
        m.cone((x, 7.6, 2.5), (x, 7.6, 41), 1.85, 1.85, WHITE, gloss=.1).cone((x, 7.6, 41), (x, 7.6, 46), 1.85, .2, WHITE, gloss=.1).cone((x, 7.6, 0), (x, 7.6, 3), 2.5, 1.7, WHITE)
        for h in (11, 20, 29, 38):
            m.cone((x, 7.6, h), (x, 7.6, h + .4), 1.9, 1.9, BLACK)
    orbiter(m, 0, 5)
    return m.fit(tall=True)


def energia():
    m = Model()
    m.cone((0, 7.9, 1.5), (0, 7.9, 48), 3.9, 3.9, WHITE, gloss=.1).cone((0, 7.9, 48), (0, 7.9, 54), 3.9, 2.4, WHITE).cone((0, 7.9, 54), (0, 7.9, 58.77), 2.4, .2, WHITE)
    for h in (18, 21, 37):
        m.cone((0, 7.9, h), (0, 7.9, h + .6), 3.95, 3.95, GREYW)
    for a in (-1, 1):
        for y in (5.6, 10.2):
            x = a * 5.9
            m.cone((x, y, 1.5), (x, y, 34), 1.96, 1.96, WHITE, gloss=.1).cone((x, y, 34), (x, y, 39.5), 1.96, .2, WHITE).cone((x, y, 12), (x, y, 13), 2.0, 2.0, GREYW).cone((x, y, 0), (x, y, 1.6), 1.5, .9, (.1, .1, .11))
    orbiter(m, 0, 6, .98)
    return m.fit(tall=True)


def ship(m, z):
    """the upper part of Starship, about 52 m"""
    STEEL = (.27, .28, .30)
    m.cone((0, 0, z), (0, 0, z + 36), 4.5, 4.5, STEEL, gloss=.45)
    a, r = z + 36, 4.5
    for h, q in ((4, 4.2), (8, 3.4), (11.5, 2.4), (14, 1.4), (15.6, .4)):
        m.cone((0, 0, a), (0, 0, z + 36 + h), r, q, STEEL, gloss=.45)
        a, r = z + 36 + h, q
    for h in range(4, 36, 4):
        m.cone((0, 0, z + h), (0, 0, z + h + .12), 4.53, 4.53, (.30, .31, .33))
    for s in (-1, 1):
        m.box((s * 4.3, -.35, z + 1), (s * 8.2, .35, z + 9), (.06, .06, .065)).box((s * 4.3, -.35, z + 9), (s * 6.4, .35, z + 13), (.06, .06, .065)).box((s * 3.6, -.3, z + 38), (s * 6.6, .3, z + 43.5), (.06, .06, .065))
    return m


def starship():
    STEEL = (.27, .28, .30)
    m = Model()
    m.cone((0, 0, 1.2), (0, 0, 71), 4.5, 4.5, STEEL, gloss=.45).cone((0, 0, 69), (0, 0, 71.5), 4.55, 4.55, BLACK)
    for h in range(5, 69, 5):
        m.cone((0, 0, h), (0, 0, h + .14), 4.53, 4.53, (.30, .31, .33))
    for i in range(4):
        a = math.pi / 2 * i + .5
        x, y = math.cos(a) * 5.4, math.sin(a) * 5.4
        m.box((x - 1.1, y - 1.1, 65.5), (x + 1.1, y + 1.1, 67.4), (.20, .20, .22), gloss=.3)
        m.stick((math.cos(a) * 4.7, math.sin(a) * 4.7, 1), (math.cos(a) * 4.7, math.sin(a) * 4.7, 20), .35, (.35, .36, .38))
    for i in range(20):
        a = math.pi / 10 * i
        m.cone((math.cos(a) * 3.8, math.sin(a) * 3.8, 0), (math.cos(a) * 3.8, math.sin(a) * 3.8, 1.4), .6, .3, (.12, .12, .13), gloss=.3)
    return ship(m, 71.5).fit(tall=True)


def n1():
    m, g = Model(), (.36, .38, .36)
    for a, b, r, q in ((1, 30, 8.5, 5.2), (32, 52, 4.9, 3.4), (54, 65, 3.3, 2.5), (67, 84, 2.3, 2.3)):
        m.cone((0, 0, a), (0, 0, b), r, q, g if a < 60 else WHITE, gloss=.1).cone((0, 0, b - 1), (0, 0, b), q * 1.02 + .05, q * 1.02, WHITE)
        for i in range(8):                                   # open trusses between the stages
            c = math.pi / 4 * i
            m.stick((math.cos(c) * q * .96, math.sin(c) * q * .96, b), (math.cos(c + .4) * q * .94, math.sin(c + .4) * q * .94, b + 2), .14, BLACK)
    m.cone((0, 0, 84), (0, 0, 93), 2.3, .6, WHITE, gloss=.1).cone((0, 0, 93), (0, 0, 104), .35, .3, WHITE).cone((0, 0, 104), (0, 0, 105.3), .3, .05, RED)
    for i in range(24):
        a = math.pi / 12 * i
        m.cone((math.cos(a) * 7.3, math.sin(a) * 7.3, 0), (math.cos(a) * 7.3, math.sin(a) * 7.3, 1.4), .6, .3, (.12, .12, .13))
    return m.fit(tall=True)


def heavy(H, d, color, up, bl, band=BLACK, fair=None, legs=False):
    """three cores side by side"""
    def side(m, H_, r):
        for a in (-1, 1):
            x = a * (d * 1.06)
            m.cone((x, 0, .022 * H), (x, 0, bl - 2.0 * d), r, r, color, gloss=.14).cone((x, 0, bl - 2.0 * d), (x, 0, bl - .6 * d), r, r * .55, up, gloss=.14).cone((x, 0, bl - .6 * d), (x, 0, bl), r * .55, r * .1, up, gloss=.14)
            m.cone((x, 0, 0), (x, 0, .022 * H), r * .6, r * .3, (.1, .1, .11)).cone((x, 0, .55 * bl), (x, 0, .56 * bl), r * 1.012, r * 1.012, band)
            if legs:
                falcon(m, H_, r, x)
        if legs:
            falcon(m, H_, r)
    return rocket(H, d, color, up, (bl * .98,), band, fair, extra=side)


def shepard():
    m = Model()
    m.cone((0, 0, 1.6), (0, 0, 13), 1.9, 1.9, WHITE, gloss=.15).cone((0, 0, 13), (0, 0, 15), 1.95, 1.95, (.3, .31, .33)).cone((0, 0, 15), (0, 0, 18), 1.85, 1.2, WHITE, gloss=.2).cone((0, 0, 18), (0, 0, 19.2), 1.2, .5, WHITE).cone((0, 0, .2), (0, 0, 1.6), .8, .5, BLACK)
    m.box((-.5, -1.85, 15.6), (.5, -1.5, 17.2), (.02, .03, .05), gloss=.8)
    for i in range(4):
        a = math.pi / 2 * i + .5
        m.stick((math.cos(a) * 1.9, math.sin(a) * 1.9, 2.4), (math.cos(a) * 3.0, math.sin(a) * 3.0, .1), .12, GREYW).box((math.cos(a) * 2.2 - .3, math.sin(a) * 2.2 - .3, 2), (math.cos(a) * 2.2 + .3, math.sin(a) * 2.2 + .3, 4.2), WHITE)
    return m.fit(tall=True)


# key, name, first flight, height m, mass t, payload to low orbit t (None = not built for it or not one clear number), country, model
ROCKETS = [
    ("v2", "V-2", 1942, 14, 12.5, None, "de", lambda: rocket(14, 1.65, WHITE, BLACK, (5.5,), BLACK, (1.65, 5), fins=BLACK)),
    ("blackarrow", "Black Arrow", 1969, 13, 18.1, None, "eu", lambda: rocket(13, 2.0, STEEL, WHITE, (6.9, 9.6), BLACK, (1.37, 3.2), nozzles=4)),
    ("electron", "Electron", 2017, 18, 13, .3, "us", lambda: rocket(18, 1.2, BLACK, BLACK, (12.1, 14.5), (.5, .5, .5), (1.2, 2.5), nozzles=4)),
    ("diamant", "Diamant A", 1965, 18.95, 18.4, .16, "eu", lambda: rocket(18.95, 1.34, WHITE, GREYW, (10, 15), RED, (.65, 2.6), fins=WHITE)),
    ("newshepard", "New Shepard", 2015, 19.2, 35, None, "us", shepard),
    ("lm11", "Long March 11", 2015, 20.8, 58, .5, "cn", lambda: rocket(20.8, 2.0, WHITE, WHITE, (9, 13, 16), BLUE, (2.0, 4))),
    ("falcon1", "Falcon 1", 2006, 21, 28, .18, "us", lambda: rocket(21, 1.7, WHITE, WHITE, (13.5, 17), BLACK, (1.5, 3.5))),
    ("juno1", "Juno I", 1958, 21.2, 29.1, .011, "us", lambda: rocket(21.2, 1.78, WHITE, BLACK, (15.5,), BLACK, (.9, 4.6), fins=BLACK)),
    ("vanguard", "Vanguard", 1957, 21.9, 10.05, .0113, "us", lambda: rocket(21.9, 1.14, GREYW, WHITE, (13.4, 18.5), BLACK, (.8, 3.0))),
    ("minotaur", "Minotaur IV", 2010, 23.88, 86.3, 1.591, "us", lambda: rocket(23.88, 2.34, GREEN, GREEN, (8.4, 14, 17), BLACK, (2.34, 6))),
    ("epsilon", "Epsilon", 2013, 24.4, 91, 1.5, "jp", lambda: rocket(24.4, 2.5, WHITE, WHITE, (11.7, 16), RED, (2.5, 7))),
    ("redstone", "Mercury-Redstone", 1960, 25.41, 29.9, None, "us", lambda: rocket(25.41, 1.78, WHITE, BLACK, (15, 17.5), BLACK, (1.9, 7.6), fins=WHITE, top="tower")),
    ("alpha", "Firefly Alpha", 2021, 29, 54, 1.03, "us", lambda: rocket(29, 1.82, BLACK, WHITE, (18, 23), ORANGE, (2.2, 5), nozzles=4)),
    ("atlasd", "Mercury-Atlas", 1960, 29.06, 117.9, 1.36, "us", lambda: rocket(29.06, 3.05, STEEL, STEEL, (20,), GREYW, (1.9, 8), nozzles=3, top="tower")),
    ("sputnikr", "Sputnik Rocket", 1957, 30, 267, .5, "ru", lambda: rocket(30, 2.95, GREYW, GREYW, (25,), BLACK, (2.0, 4.2), boost=(4, 19.2, 2.68, GREYW, 1), nozzles=4)),
    ("vega", "Vega", 2012, 30, 137, None, "eu", lambda: rocket(30, 3.0, WHITE, WHITE, (11.2, 18.5, 22), BLUE, (2.6, 7.9))),
    ("titan2", "Gemini-Titan", 1964, 33.2, 154, 3.58, "us", lambda: rocket(33.2, 3.05, GREYW, GREYW, (21.5, 27), BLACK, (3.05, 5.8), nozzles=2, top="cap")),
    ("vegac", "Vega C", 2022, 34.8, 210, None, "eu", lambda: rocket(34.8, 3.4, WHITE, WHITE, (13.4, 21.5, 25), BLUE, (3.3, 9.0))),
    ("delta2", "Delta II", 1989, 38.9, None, None, "us", lambda: rocket(38.9, 2.44, (.16, .42, .45), WHITE, (26, 29), BLACK, (2.9, 8.5), boost=(6, 13, 1.02, WHITE))),
    ("antares", "Antares", 2013, 42.5, None, 8, "us", lambda: rocket(42.5, 3.9, WHITE, WHITE, (27.6, 32.5), BLACK, (3.9, 9.9), nozzles=2)),
    ("lvm3", "LVM3", 2014, 43.43, 640, 10, "in", lambda: rocket(43.43, 4.0, GREYW, WHITE, (21, 33), RED, (5.0, 10.5), boost=(2, 26, 3.2, WHITE), nozzles=2)),
    ("pslv", "PSLV", 1993, 44, 320, 3.8, "in", lambda: rocket(44, 2.8, WHITE, COPPER, (20, 33, 36), RED, (3.2, 8.3), boost=(6, 14, 1.0, WHITE))),
    ("soyuz2", "Soyuz-2", 2004, 46.3, 312, None, "ru", lambda: rocket(46.3, 2.95, GREYW, WHITE, (27.1, 34), (.22, .24, .22), (3.9, 11.4), boost=(4, 19.6, 2.68, GREYW, 1), nozzles=4)),
    ("nuri", "Nuri", 2021, 47.2, 200, 3.3, "kr", lambda: rocket(47.2, 3.5, WHITE, WHITE, (21.6, 32), BLUE, (2.7, 7.5), nozzles=4)),
    ("gslv", "GSLV", 2001, 49.13, 414.75, 6, "in", lambda: rocket(49.13, 2.8, WHITE, WHITE, (20, 32), COPPER, (4.0, 9), boost=(4, 19.7, 2.1, WHITE))),
    ("ariane1", "Ariane 1", 1979, 50, 207.2, 4.85, "eu", lambda: rocket(50, 3.8, WHITE, WHITE, (18.4, 30, 39), BLACK, (3.2, 8.6), nozzles=4)),
    ("ariane5", "Ariane 5", 1996, 52, 777, None, "eu", lambda: rocket(52, 5.4, ORANGE, WHITE, (30.5,), BLACK, (5.4, 17), boost=(2, 31.6, 3.06, WHITE))),
    ("h2a", "H-IIA", 2001, 53, 445, 15, "jp", lambda: rocket(53, 4.0, ORANGE, WHITE, (35.5,), BLACK, (4.07, 12), boost=(4, 15.1, 2.5, WHITE))),
    ("lm7", "Long March 7", 2016, 53.1, 597, 13.5, "cn", lambda: rocket(53.1, 3.35, WHITE, WHITE, (26, 38), BLUE, (4.2, 12.7), boost=(4, 27, 2.25, WHITE), nozzles=2)),
    ("shuttle", "Space Shuttle", 1981, 56, 2030, 27.5, "us", shuttle),
    ("lm3b", "Long March 3B", 1996, 56.3, 458.97, 11.5, "cn", lambda: rocket(56.3, 3.35, WHITE, WHITE, (23.3, 35, 45), BLUE, (4.0, 9.6), boost=(4, 15.33, 2.25, WHITE), nozzles=4)),
    ("h2b", "H-IIB", 2009, 56.6, 531, 19, "jp", lambda: rocket(56.6, 5.2, ORANGE, WHITE, (36,), BLACK, (5.1, 15), boost=(4, 15.1, 2.5, WHITE), nozzles=2)),
    ("lm5", "Long March 5", 2016, 56.97, 851.8, 25, "cn", lambda: rocket(56.97, 5.0, WHITE, WHITE, (33, 44), BLUE, (5.2, 12.5), boost=(4, 27.6, 3.35, WHITE), nozzles=2)),
    ("proton", "Proton-M", 2001, 58.2, 705, 23, "ru", lambda: rocket(58.2, 4.1, WHITE, WHITE, (21.2, 38, 42), GREYW, (4.35, 15), boost=(6, 19.5, 1.6, WHITE))),
    ("lm2f", "Long March 2F", 1999, 58.34, 464, 8.4, "cn", lambda: rocket(58.34, 3.35, WHITE, WHITE, (28, 41), BLUE, (3.8, 16), boost=(4, 15.33, 2.25, WHITE), nozzles=4, top="tower")),
    ("ariane4", "Ariane 4", 1988, 58.72, 470, 7.6, "eu", lambda: rocket(58.72, 3.8, WHITE, WHITE, (25, 37, 48), BLACK, (4.0, 9.6), boost=(4, 19, 2.2, WHITE), nozzles=4)),
    ("energia", "Energia", 1987, 58.77, 2400, 100, "ru", energia),
    ("vulcan", "Vulcan Centaur", 2024, 61.6, 546.7, 27.2, "us", lambda: rocket(61.6, 5.4, (.42, .04, .05), WHITE, (33.3, 45), BLACK, (5.4, 15.5), boost=(4, 21.98, 1.62, WHITE), nozzles=2)),
    ("atlas5", "Atlas V", 2002, 62.5, 590, 18.85, "us", lambda: rocket(62.5, 3.81, COPPER, WHITE, (32.5,), BLACK, (5.4, 23.5), boost=(4, 20.1, 1.6, WHITE), nozzles=2)),
    ("titan4", "Titan IV", 1989, 63.1, 943.05, 21.68, "us", lambda: rocket(63.1, 3.05, GREYW, GREYW, (27, 37), BLACK, (5.1, 26), boost=(2, 34, 3.2, WHITE), nozzles=2)),
    ("h3", "H3", 2023, 63, None, None, "jp", lambda: rocket(63, 5.27, ORANGE, WHITE, (37, 47), BLACK, (5.27, 16.4), boost=(4, 15, 2.5, WHITE), nozzles=2)),
    ("falcon9", "Falcon 9", 2010, 69.8, 549, 22.8, "us", lambda: rocket(69.8, 3.7, WHITE, WHITE, (41.2, 47.5), BLACK, (5.2, 13.1), nozzles=4, extra=falcon)),
    ("falconh", "Falcon Heavy", 2018, 70, 1420, 63.8, "us", lambda: heavy(70, 3.7, WHITE, WHITE, 44, fair=(5.2, 13.1), legs=True)),
    ("delta4h", "Delta IV Heavy", 2004, 70.7, 733, 28.37, "us", lambda: heavy(70.7, 5.1, ORANGE, WHITE, 46, fair=(5.1, 19.1))),
    ("newglenn", "New Glenn", 2025, 98, None, 45, "us", lambda: rocket(98, 7.0, WHITE, WHITE, (57.5, 74), BLUE, (7.0, 21.9), nozzles=5)),
    ("sls", "Space Launch System", 2022, 98.1, 2608, 95, "us", lambda: rocket(98.1, 8.4, ORANGE, WHITE, (64.6, 76), BLACK, (5.1, 20), boost=(2, 54, 3.7, WHITE), nozzles=4, top="tower")),
    ("n1", "N1", 1969, 105.3, 2750, 95, "ru", n1),
    ("starship", "Starship", 2023, 123.1, 5000, None, "us", starship),
]
def flag(m, land):
    """the flag of the country on the highest straight part of the rocket"""
    if land not in FLAG:
        return m
    Z = [q for q in m.q if q[0] == 2 and abs(q[1]) + abs(q[2]) < 1e-3 and q[7] - q[3] > .06 and abs(q[4] - q[8]) < .05 * q[4]]
    if not Z:
        return m
    q = max(Z, key=lambda q: q[7])
    r, z = q[4], (q[3] * .42 + q[7] * .58)
    w, h = .58 * r, min(.40 * r, (q[7] - q[3]) * .3)
    def part(a, b, c, d, col, up=0.0):                       # parts of the flag, 0..1 from left to right and from top to bottom
        m.box((-w + 2 * w * a, -(1.035 + up) * r, z + h - 2 * h * d), (-w + 2 * w * b, -.80 * r, z + h - 2 * h * c), col, gloss=.1)
    for p in FLAG[land]:
        part(*p)
    return m


_w, _r, _b, _y = (.72, .72, .72), (.60, .03, .04), (.03, .07, .36), (.85, .62, .05)
FLAG = {"us": [(0, 1, i / 7, (i + 1) / 7, _r if i % 2 == 0 else _w) for i in range(7)] + [(0, .42, 0, 4 / 7, _b, .01)], "ru": [(0, 1, 0, 1 / 3, _w), (0, 1, 1 / 3, 2 / 3, _b), (0, 1, 2 / 3, 1, _r)],
        "cn": [(0, 1, 0, 1, _r), (.10, .28, .15, .42, _y, .01), (.36, .42, .10, .19, _y, .01), (.42, .48, .24, .33, _y, .01), (.42, .48, .40, .49, _y, .01)], "jp": [(0, 1, 0, 1, _w), (.36, .64, .22, .78, _r, .01), (.30, .70, .33, .67, _r, .01)],
        "in": [(0, 1, 0, 1 / 3, (.85, .33, .05)), (0, 1, 1 / 3, 2 / 3, _w), (0, 1, 2 / 3, 1, (.03, .30, .06)), (.46, .54, .42, .58, _b, .01)], "eu": [(0, 1, 0, 1, _b)] + [(.5 + .24 * math.cos(i * math.pi / 6) - .025, .5 + .24 * math.cos(i * math.pi / 6) + .025, .5 + .34 * math.sin(i * math.pi / 6) - .035, .5 + .34 * math.sin(i * math.pi / 6) + .035, _y, .01) for i in range(12)],
        "fr": [(0, 1 / 3, 0, 1, _b), (1 / 3, 2 / 3, 0, 1, _w), (2 / 3, 1, 0, 1, _r)]}
for k, name, year, h, mass, load, land, make in ROCKETS:
    make = (lambda f, c: lambda: flag(f(), c))(make, {"diamant": "fr", "blackarrow": "", "v2": ""}.get(k, land))
    add("r" + k, name, f"First flight {year}", h, make, tall=True, wide=.60 if k not in ("shuttle", "energia") else .75, turns=.3, face=-18 if k in ("shuttle", "energia") else 20, see=1.06, about=k in ("delta2",))
    D.A["r" + k].update(more=True, first=year, land=land, tons=mass, load=load)
D.A["saturn5"].update(first=1967, land="us", tons=2900, load=140, wide=.60)
ROCKET = [f"r{q[0]}" for q in ROCKETS] + ["saturn5"]


# ------------------------------------------------------------------------------------------------------------------ spacecraft
def sputnik1():
    m = Model().ball((0, 0, 0), .29, (.72, .73, .75), gloss=.7)
    for a, b in ((.5, .35), (.5, -.35), (-.5, .35), (-.5, -.35)):
        m.stick((.2 * a, .2 * b, .1), (-2.1 * abs(a) * 1.1, 1.1 * b * 2, -.3 + a * .5), .012, STEEL)
    return m.fit(size=.58)


def voyager():
    m = Model()
    for i in range(6):
        a, b = i / 6, (i + 1) / 6
        m.cone((0, 0, .55 * a * a), (0, 0, .55 * b * b), 1.83 * a + .02, 1.83 * b, WHITE, gloss=.15)
    m.cone((0, 0, -.5), (0, 0, 0), .9, .9, (.5, .36, .12), gloss=.4).cone((0, 0, .5), (0, 0, 1.1), .03, .03, W2).cone((0, 0, 1.1), (0, 0, 1.2), .28, .2, WHITE)
    m.stick((.8, 0, -.3), (3.4, .2, -.5), .05, STEEL).box((2.9, -.1, -.9), (3.5, .5, -.4), (.2, .2, .22)).stick((-.8, 0, -.3), (-3.3, 0, -.9), .05, STEEL)
    for i in range(3):
        m.cone((-2.0 - i * .55, 0, -.62 - i * .12), (-2.45 - i * .55, 0, -.72 - i * .12), .2, .2, BLACK)
    for a in (-1, 1):
        m.stick((0, .6, -.3), (a * 2.4, 2.4, -.8), .012, GREYW)
    return m.fit(size=3.66)


W2 = (.75, .75, .75)


def rover():
    m = Model()
    m.box((-1.1, -.75, .72), (.85, .75, 1.12), WHITE, gloss=.1).box((-1.0, -.65, 1.12), (.7, .65, 1.17), (.45, .46, .48))
    m.cone((-1.25, 0, .85), (-1.75, 0, 1.35), .33, .30, (.25, .25, .27)).stick((.6, -.45, 1.1), (.6, -.45, 2.0), .07, WHITE).box((.48, -.75, 1.98), (.78, -.15, 2.2), WHITE).ball((.80, -.45, 2.09), .08, (.02, .02, .03), gloss=.8)
    m.stick((.85, .3, .95), (1.5, .3, 1.25), .06, WHITE).stick((1.5, .3, 1.25), (1.75, .3, .7), .06, WHITE).cone((1.75, .3, .45), (1.75, .3, .75), .14, .14, GREYW)
    for s in (-1, 1):
        for x in (-1.1, .05, 1.15):
            m.cone((x, s * .95, .25), (x, s * 1.33, .25), .25, .25, (.10, .10, .11), gloss=.25).cone((x, s * .94, .25), (x, s * 1.34, .25), .15, .15, (.28, .28, .30))
            m.stick((x, s * .95, .3), (x * .4, s * .8, .85), .045, GREYW)
    return m.fit(size=3.0)


def lander():
    m, g = Model(), (.72, .42, .10)
    m.cone((0, 0, 1.5), (0, 0, 3.2), 2.1, 2.1, g, gloss=.5, paint=4).cone((0, 0, .5), (0, 0, 1.5), .75, .3, BLACK).box((-1.3, -1.5, 3.2), (1.3, 1.2, 5.6), GREYW, gloss=.2).cone((0, -1.75, 4.4), (0, -1.3, 4.4), 1.15, 1.25, GREYW)
    m.cone((0, 0, 5.6), (0, 0, 6.2), .8, .6, (.4, .41, .43)).stick((1.0, .6, 5.6), (1.0, .6, 6.9), .04, STEEL).cone((1.0, .6, 6.75), (1.0, .55, 7.04), .1, .4, WHITE).box((-1.5, .4, 3.4), (-1.2, 1.1, 4.8), BLACK).box((1.2, .4, 3.4), (1.5, 1.1, 4.8), BLACK)
    for s in (-.55, .55):
        m.box((s - .25, -1.93, 4.5), (s + .25, -1.85, 5.0), (.02, .02, .03), gloss=.8)
    for i in range(4):
        a = math.pi / 2 * i + math.pi / 4
        x, y = math.cos(a), math.sin(a)
        m.stick((x * 2, y * 2, 2.9), (x * 4.2, y * 4.2, .15), .10, g).stick((x * 2, y * 2, 1.6), (x * 3.6, y * 3.6, .9), .06, g).cone((x * 4.2, y * 4.2, 0), (x * 4.2, y * 4.2, .14), .47, .42, g)
    return m.fit(tall=True)


def soyuzcraft():
    m, g = Model(), (.20, .26, .22)
    m.ball((-2.6, 0, 0), 1.15, g).cone((-1.5, 0, 0), (.3, 0, 0), .75, 1.1, g).cone((.3, 0, 0), (2.9, 0, 0), 1.1, 1.3, g).cone((2.9, 0, 0), (3.3, 0, 0), 1.36, 1.36, WHITE).stick((-3.7, 0, 0), (-4.15, 0, 0), .16, STEEL)
    for s in (-1, 1):
        m.box((1.0, s * 1.5, -.03), (2.5, s * 5.3, .03), (.03, .05, .20), gloss=.35, paint=2).stick((1.7, s, 0), (1.7, s * 1.6, 0), .06, STEEL)
    return m.fit(size=7.48)


def dragon():
    m = Model()
    m.cone((0, 0, 0), (0, 0, 3.7), 1.85, 1.85, WHITE, gloss=.25).box((-1.0, -1.93, .2), (1.0, -1.5, 3.5), (.03, .04, .07), gloss=.4, paint=2).cone((0, 0, 3.7), (0, 0, 4.1), 1.95, 2.0, (.12, .12, .13)).cone((0, 0, 4.1), (0, 0, 7.2), 2.0, 1.05, WHITE, gloss=.35).cone((0, 0, 7.2), (0, 0, 8.1), 1.05, .25, WHITE, gloss=.35)
    for i in range(4):
        a = math.pi / 2 * i + .785
        x, y = math.cos(a), math.sin(a)
        m.stick((x * 1.85, y * 1.85, 4.6), (x * 1.3, y * 1.3, 6.5), .34, WHITE).box((x * 1.85 - .1, y * 1.85 - .1, .1), (x * 2.5 + .1, y * 2.5 + .1, 1.6), WHITE)
    for x in (-.45, .45):
        m.ball((x, -1.50, 5.7), .24, (.02, .03, .05), gloss=.9)
    return m.fit(tall=True)


def apollo():
    m = Model()
    m.cone((-3.7, 0, 0), (3.8, 0, 0), 1.95, 1.95, (.62, .63, .66), gloss=.45).cone((3.8, 0, 0), (7.0, 0, 0), 1.95, .5, (.68, .69, .72), gloss=.55).cone((7.0, 0, 0), (7.3, 0, 0), .4, .25, GREYW).cone((-6.5, 0, 0), (-3.7, 0, 0), 1.25, .45, (.16, .15, .15), gloss=.3)
    for i in range(4):
        a = math.pi / 2 * i + .4
        m.cone((1.6, math.cos(a) * 2.05, math.sin(a) * 2.05), (2.2, math.cos(a) * 2.05, math.sin(a) * 2.05), .12, .2, WHITE)
    for y in (-.5, .5):
        m.ball((5.2, y, 1.15), .2, (.02, .02, .03), gloss=.9)
    return m.fit(size=11.0)


CRAFT = [("csputnik", "Sputnik 1", "First satellite", .58, sputnik1, dict(wide=2.2, lie=R.turn(0, 0, 20))), ("crover", "Curiosity Rover", "Drives on Mars", 3.0, rover, dict(wide=1.3, face=25)), ("cvoyager", "Voyager 1", "Its dish", 3.66, voyager, dict(wide=1.9, lie=R.turn(0, 0, -48))),
         ("clander", "Apollo Lunar Module", "Landed on the Moon", 7.04, lander, dict(tall=True, wide=1.3, face=20)), ("csoyuz", "Soyuz Spacecraft", "Flies since 1967", 7.48, soyuzcraft, dict(wide=1.1, lie=R.turn(0, 0, 18))), ("cdragon", "Crew Dragon", "To the Space Station", 8.1, dragon, dict(tall=True, wide=.65, face=10)),
         ("capollo", "Apollo Spacecraft", "Flew to the Moon", 11.0, apollo, dict(wide=1.05, lie=R.turn(0, 14, 0))), ("corbiter", "Shuttle Orbiter", "Space plane", 37.24, lambda: (lambda m: (orbiter(m, 0, 0), m.fit(tall=True))[1])(Model()), dict(tall=True, wide=.75, face=-20)),
         ("cstarship", "Starship Spacecraft", "Upper part of the rocket", 52.1, lambda: ship(Model(), 0).fit(tall=True), dict(tall=True, wide=.5, face=12))]
for k, name, tag, m_, make, o in CRAFT:
    add(k, name, tag, m_, make, turns=.3, **o)
    D.A[k].update(more=True)
CRAFTS = ["astronaut"] + [q[0] for q in CRAFT] + ["hubble", "webb", "iss"]

# ------------------------------------------------------------------------------------------------------------------ galaxies
WARM, YOUNG, NEUTRAL = (1.15, .88, .66), (.80, .95, 1.25), (1, .97, 1)
# key, name, diameter in light-years, distance in light-years, form, how far it is turned to us
GALAXIES = [
    ("leo1", "Leo I", 2000, 820e3, "e", 30), ("ic10", "IC 10", 5000, 2.5e6, "i", 35), ("m32", "Messier 32", 8000, 2.49e6, "e", 20), ("ngc6822", "Barnard's Galaxy", 9200, 1.63e6, "i", 40), ("m110", "Messier 110", 17050, 2.69e6, "e", 30),
    ("smc", "Small Magellanic Cloud", 18900, 203.7e3, "i", 30), ("lmc", "Large Magellanic Cloud", 32200, 163e3, "i", 45), ("m82", "Cigar Galaxy", 40800, 12e6, "i", 9), ("m64", "Black Eye Galaxy", 53800, 17.3e6, "a", 34), ("m33", "Triangulum Galaxy", 61100, 2.83e6, "s", 42),
    ("m105", "Messier 105", 67100, 36.6e6, "e", 20), ("m94", "Messier 94", 68200, 16e6, "a", 48), ("m51", "Whirlpool Galaxy", 76900, 23.5e6, "s", 62), ("m96", "Messier 96", 78000, 31e6, "a", 40), ("m95", "Messier 95", 80130, 32.6e6, "b", 46), ("m66", "Messier 66", 85200, 31.3e6, "b", 30),
    ("m74", "Phantom Galaxy", 85300, 30e6, "s", 70), ("ngc6946", "Fireworks Galaxy", 87300, 25.2e6, "s", 58), ("ngc2403", "NGC 2403", 90300, 9.65e6, "s", 34), ("m77", "Messier 77", 90000, 35e6, "a", 55), ("m61", "Messier 61", 92300, 53.7e6, "b", 60), ("m81", "Bode's Galaxy", 96000, 12e6, "s", 36),
    ("m99", "Messier 99", 98130, 45.2e6, "s", 55), ("m104", "Sombrero Galaxy", 105400, 31.1e6, "a", 7), ("m91", "Messier 91", 105500, 63e6, "b", 42), ("m63", "Sunflower Galaxy", 110000, 29.3e6, "s", 33), ("m65", "Messier 65", 113500, 41.5e6, "a", 18), ("m83", "Southern Pinwheel", 118000, 14.7e6, "b", 62),
    ("ngc253", "Sculptor Galaxy", 120500, 11.4e6, "s", 16), ("cena", "Centaurus A", 123000, 12e6, "d", 30), ("ngc1300", "NGC 1300", 130000, 61.3e6, "b", 48), ("ngc891", "NGC 891", 130700, 27.3e6, "a", 3), ("m88", "Messier 88", 131250, 58.7e6, "s", 30), ("m90", "Messier 90", 132200, 58.7e6, "a", 24),
    ("gm87", "Messier 87", 132000, 53.5e6, "e", 20), ("m58", "Messier 58", 133000, 68e6, "b", 44), ("ngc7331", "NGC 7331", 146000, 43.8e6, "s", 20), ("hoag", "Hoag's Object", 148000, 594e6, "r", 62), ("ic342", "Hidden Galaxy", 150000, 10.7e6, "s", 66), ("m106", "Messier 106", 151700, 23.7e6, "s", 28),
    ("m49", "Messier 49", 159000, 55.9e6, "e", 20), ("m100", "Messier 100", 166000, 55e6, "s", 58), ("ngc4565", "Needle Galaxy", 176000, 38.2e6, "a", 3), ("m109", "Messier 109", 176170, 67.2e6, "b", 50), ("cartwheel", "Cartwheel Galaxy", 188000, 500e6, "r", 46), ("ngc1365", "NGC 1365", 202000, 74e6, "b", 44),
    ("m101", "Pinwheel Galaxy", 252000, 21.6e6, "s", 66), ("ngc1275", "Perseus A", 295000, 225e6, "d", 30), ("ugc2885", "Rubin's Galaxy", 438000, 274e6, "s", 38), ("herca", "Hercules A", 460000, 2.26e9, "e", 20), ("ngc6872", "Condor Galaxy", 716000, 212e6, "b", 28), ("eso306", "ESO 306-17", 1070000, 517e6, "e", 20),
    ("ic1101", "IC 1101", 1696000, 1.127e9, "e", 20)]
FORM = {"s": (51, 1.0, (YOUNG, NEUTRAL)), "b": (56, 1.0, (NEUTRAL, YOUNG)), "a": (60, 1.0, (WARM, NEUTRAL)), "i": (58, 1.0, (YOUNG,)), "e": (57, 1.0, (WARM,)), "d": (61, 1.0, (WARM,)), "r": (59, 1.0, (NEUTRAL, YOUNG))}
TAG = {"s": "Spiral galaxy", "b": "Barred spiral galaxy", "a": "Spiral galaxy with a bright center", "i": "Irregular galaxy", "e": "Elliptical galaxy", "d": "Galaxy with a dust lane", "r": "Ring galaxy"}
for i, (k, name, ly, far, form, tilt) in enumerate(GALAXIES):
    q, p, c = FORM[form]
    add("g" + k, name, TAG[form], ly * LY, None, (dict(cloud(q, p, 2.0 + 3.7 * i), color=c[i % len(c)]),), about=True, lie=R.turn((-1) ** i * 9 if form not in "ed" else 30 * i, 0, tilt), turns=.5, see=.88, wide=1.0)
    D.A["g" + k].update(more=True, ly=far, form=form)
D.A["andromeda"].update(ly=2.5e6, form="s")
D.A["milkyway"].update(form="b")
GALAXY = ["g" + q[0] for q in GALAXIES] + ["milkyway", "andromeda"]

# ------------------------------------------------------------------------------------------------------------------ black holes
# mass in Suns. Near ones: distance in light-years
D.A["ton618"].update(suns_mass=4.07e10, km=5.906 * 4.07e10)
D.A["holm15"].update(suns_mass=2.16e10, km=5.906 * 2.16e10)
D.A["oj287"].update(suns_mass=1.835e10, km=5.906 * 1.835e10)
D.A["m87"].update(suns_mass=6.51e9, km=5.906 * 6.51e9)
HOLES = [("gro0422", "GRO J0422+32", 3.97, 8100), ("v404", "V404 Cygni", 9, 7800), ("gaia1", "Gaia BH1", 8.69, 1560), ("gaia2", "Gaia BH2", 8.89, 3800), ("gw150914", "GW150914", 62, None), ("gw190521", "GW190521", 142, None), ("gw231123", "GW231123", 225, None),
         ("hm49", "Messier 49 core", 5.6e8, 55.9e6), ("hn1399", "NGC 1399 core", 5e8, None), ("hm104", "Sombrero core", 6.4e8, 31.1e6), ("hj1342", "ULAS J1342", 8e8, None), ("h3c273", "3C 273", 8.86e8, None), ("hcyga", "Cygnus A", 1e9, None), ("hn1277", "NGC 1277 core", 1.2e9, None), ("hn7768", "NGC 7768 core", 1.3e9, None),
         ("hpon", "Poniua'ena", 1.5e9, None), ("hm84", "Messier 84 core", 1.5e9, 54.9e6), ("hn3115", "NGC 3115 core", 2e9, None), ("hj1120", "ULAS J1120", 2e9, None), ("hq0906", "Q0906+6930", 2e9, None), ("hn1271", "NGC 1271 core", 3e9, None), ("ha1836", "Abell 1836 core", 3.61e9, None), ("hherca", "Hercules A core", 4e9, 2.26e9), ("hm60", "Messier 60 core", 4.5e9, 56.7e6),
         ("hcid", "CID-947", 6.9e9, None), ("hn5419", "NGC 5419 core", 7.2e9, None), ("hn3842", "NGC 3842 core", 9.55e9, None), ("hn1281", "NGC 1281 core", 1e10, None), ("hpso", "PSO J334", 1e10, None), ("hrxj", "RX J1532 core", 1e10, None), ("hn1270", "NGC 1270 core", 1.2e10, None), ("hn1600", "NGC 1600 core", 1.7e10, None),
         ("hn4889", "NGC 4889 core", 2.1e10, None), ("h3c454", "3C 454.3", 2.4e10, None), ("heso383", "ESO 383-76 core", 2.51e10, None), ("hugc", "UGC 10143 core", 2.63e10, None), ("heso444", "ESO 444-46 core", 2.69e10, None), ("h4c37", "4C +37.11", 2.8e10, None), ("hn6166", "NGC 6166 core", 2.84e10, None), ("hh1821", "H1821+643", 3e10, None),
         ("ha1201", "Abell 1201 core", 3.27e10, None), ("hsmss", "SMSS J2157", 3.4e10, None), ("ha402", "Abell 402 core", 4.52e10, None), ("ha1689", "Abell 1689 core", 8.53e10, None), ("hic1101", "IC 1101 core", 9.33e10, 1.127e9), ("hphoenix", "Phoenix A", 1e11, None)]
DISC = [(1, .62, .28), (1, .50, .20), (1, .74, .46), (.72, .84, 1.25), (1, .42, .22), (1.0, .80, .60), (.85, .70, 1.15)]
HOLES += [("hm61", "Messier 61 core", 5e6, 53.7e6), ("hucd1", "M60-UCD1 core", 2e7, None), ("hm82", "Cigar Galaxy core", 3e7, 12e6), ("hcena", "Centaurus A core", 5.5e7, 12e6), ("hm81", "Bode's Galaxy core", 7e7, 12e6), ("hm88", "Messier 88 core", 8e7, 58.7e6), ("hm59", "Messier 59 core", 2.7e8, 50e6),
          ("hn1275", "Perseus A core", 3.4e8, 225e6), ("hn4261", "NGC 4261 core", 4e8, None)]
for i, (k, name, m, far) in enumerate(HOLES):
    D.add("b" + k, name, "hole", "Black hole", 5.906 * m, "", suns_mass=m, about=True, more=True, ly=far, disc=DISC[i * 3 % len(DISC)], lean=(-16, 9, -4, 15, 0, -22, 6)[i % 7])
for k, far in (("sgra", 26700), ("m31", 2.5e6), ("m87", 53.5e6), ("cygnus", 7200), ("gaia3", 1926)):
    D.A[k]["ly"] = far
HOLE = sorted([k for k, q in D.A.items() if q["kind"] == "hole"], key=lambda k: D.A[k]["km"])

D.METRIC.update(tons=("Mass at launch", "How heavy is it?", "tons", 0, "Mass at Launch"), load=("Payload", "How much can it lift?", "tons", 1, "Payload to Orbit"), first=("First flight", "When did it fly?", "", 0, "First Flight"))
WORDS = {"tons": "Mass at Launch", "load": "Payload to Orbit", "first": "First Flight", "holes": "Mass", "ly": "Distance From Earth"}


def ideas():
    """-> (family, key, title, things, number under the names or None, heroes). One idea per video"""
    A, out = D.A, []
    size = lambda L: sorted(dict.fromkeys(L), key=lambda k: A[k]["km"])                                        # noqa: E731

    def put(fam, key, title, L, m, h):
        L = [k for k in size(L) if not m or D.value(k, m) is not None and (m != "holes" or A[k]["kind"] == "hole")]
        if len(L) >= 9:
            out.append((fam, key, title, L, m, [k for k in h if k in L][:4] or L[-4:]))
    sets = [("all", "Rocket", ROCKET, ["rstarship", "saturn5", "rshuttle", "rfalcon9"]), ("big", "Giant Rocket", [k for k in ROCKET if A[k]["km"] >= .056], ["rstarship", "rsls", "saturn5", "rn1"]), ("small", "Small Rocket", [k for k in ROCKET if A[k]["km"] <= .0395], ["rdelta2", "rtitan2", "relectron", "rv2"]),
            ("us", "American Rocket", [k for k in ROCKET if A[k]["land"] == "us"], ["rstarship", "saturn5", "rshuttle", "rfalconh"]), ("world", "European and Asian Rocket", [k for k in ROCKET if A[k]["land"] not in ("us", "ru")], ["rariane5", "rlm5", "rh3", "rlvm3"]),
            ("old", "Old Space Race Rocket", [k for k in ROCKET if A[k]["first"] < 1975], ["saturn5", "rn1", "rtitan2", "rsputnikr"]), ("new", "Modern Rocket", [k for k in ROCKET if A[k]["first"] >= 2010], ["rstarship", "rsls", "rnewglenn", "rfalcon9"])]
    for s, name, L, h in sets:
        put("rocket", f"{s}|km", {"all": "Starship vs Saturn V and More: Rocket Size Comparison", "big": "The Biggest Rockets in the World: Real Height"}.get(s, f"{name} Size Comparison: Real Height in 3D"), L + ["astronaut"] + ["pyramid", "eiffel"] * (s in ("all", "big", "us")), None, h)
        for m, t in (("tons", "{}s Compared: The Real Mass at Launch"), ("load", "{}s Compared: How Much They Lift to Space"), ("first", "{}s Compared: The Year of the First Flight")):
            put("rocket", f"{s}|{m}", t.format(name), L, m, h)
    put("craft", "all|km", "From Sputnik to the Space Station: Spacecraft Size Comparison", CRAFTS + ["saturn5", "rstarship"], None, ["iss", "corbiter", "clander", "webb"])
    f = lambda *t: [k for k in GALAXY if A[k]["form"] in t]                                                     # noqa: E731
    near = [k for k in GALAXY if A[k].get("ly") and A[k]["ly"] < 2.0e7] + ["milkyway"]
    messier = [k for k in GALAXY if k[1:] in ("m31", "gm87") or k[1] == "m" and k[2:].isdigit()] + ["andromeda"]
    for s, t, L, h in (("all", "Milky Way vs the Biggest Galaxies: Size Comparison", GALAXY + ["orion", "crab"], ["gic1101", "andromeda", "milkyway", "gm104"]), ("spiral", "Spiral Galaxies Compared: The Real Size in 3D", f("s", "a"), ["gm101", "andromeda", "gm51", "gm104"]),
                       ("bar", "Barred Galaxies Like the Milky Way: Real Size", f("b"), ["gngc6872", "gngc1300", "milkyway", "gm83"]), ("round", "Giant Elliptical Galaxies: The Real Size in 3D", f("e", "d") + ["milkyway"], ["gic1101", "gherca", "gcena", "milkyway"]),
                       ("messier", "Messier Galaxies Compared: The Real Size in 3D", messier, ["gm101", "andromeda", "gm51", "gm104"]), ("near", "The Nearest Galaxies Compared: Real Size", near, ["andromeda", "milkyway", "gm33", "glmc"]), ("odd", "The Strangest Galaxies: Rings, Dwarfs and Giants in Real Size", f("r", "i", "d") + ["milkyway", "gngc6872", "gm104"], ["gcartwheel", "ghoag", "gcena", "gngc6872"])):
        put("galaxy", f"{s}|km", t, L, None, h)
        put("galaxy", f"{s}|ly", {"all": "How Far Are the Galaxies? The Real Distance From Earth", "near": "The Nearest Galaxies: The Real Distance From Earth"}.get(s, t.split(":")[0] + ": The Real Distance From Earth"), L, "ly", h)
    M = lambda a, b: [k for k in HOLE if a <= A[k]["suns_mass"] < b]                                            # noqa: E731
    core = [k for k in HOLE if "core" in A[k]["name"] or k in ("sgra", "m87")]
    for s, t, L, h in (("all", "The Biggest Black Holes vs Earth and Sun: Size Comparison", HOLE + ["earth", "jupiter", "sun"], ["bhphoenix", "ton618", "m87", "sgra"]), ("small", "Small Black Holes Beside the Earth: The Real Size", M(0, 1e3) + ["everest", "moon", "earth", "mars", "chicxulub", "ceres"], ["bgw231123", "cygnus", "earth", "moon"]),
                       ("giant", "The Largest Black Holes Ever Measured: Real Size", M(1e10, 1e12) + ["sun", "betelgeuse"], ["bhphoenix", "ton618", "holm15", "sun"]), ("core", "Black Holes in the Hearts of Galaxies: Real Size", core, ["bhic1101", "m87", "bhm104", "sgra"]),
                       ("star", "Black Holes vs Stars: The Real Size in 3D", ["sgra", "bhm61", "m31", "bhm81", "m87", "bhn1600", "ton618", "bhphoenix", "sun", "sirius", "rigel", "betelgeuse", "vycma", "earth", "jupiter"], ["ton618", "sun", "earth", "jupiter"])):
        put("blackhole", f"{s}|km", t, L, None, h)
        if s != "star":
            put("blackhole", f"{s}|suns", {"all": "Black Holes Compared: The Real Mass in Suns", "small": "Small Black Holes: The Real Mass in Suns", "giant": "The Heaviest Black Holes Ever Measured", "core": "Black Holes in the Hearts of Galaxies: The Real Mass"}[s], L, "holes", h)
    return out
