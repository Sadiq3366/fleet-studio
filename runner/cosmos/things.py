"""Real things from the proton to the universe, as 3D models for ray.py, with their true size.
Sizes: published measurements; "~" = the size differs from one to the next, or scientists still measure.
Every model stands on z = -1 and is 2 units big in the direction that is measured (width, or height for towers and rockets)."""
import math

import numpy as np

from cosmos import data as D
from cosmos import ray as R

W, GREY, DARK, GOLD = (.80, .80, .80), (.35, .36, .38), (.06, .06, .07), (.85, .55, .16)
ATOM = {"H": (.82, .82, .84, .31), "C": (.045, .048, .055, .76), "N": (.06, .12, .85, .71), "O": (.80, .035, .03, .66), "Na": (.42, .16, .80, .95), "Cl": (.10, .62, .14, 1.02), "Si": (.10, .25, .80, 1.1)}


class Model:
    def __init__(self):
        self.q = []

    def put(self, kind, a, r, b=(0, 0, 0), r2=0.0, c=W, gloss=.05, light=0.0, paint=0):
        self.q.append([kind, *a, r, *b, r2, *c[:3], gloss, light, paint, 0])
        return self

    def ball(self, a, r, c=W, **k):
        return self.put(0, a, r, c=c, **k)

    def stick(self, a, b, r, c=W, **k):
        return self.put(1, a, r, b, c=c, **k) if np.linalg.norm(np.subtract(a, b)) > 1e-6 else self.ball(a, r, c, **k)

    def cone(self, a, b, r, r2, c=W, **k):
        return self.put(2, a, r, b, r2, c, **k)

    def box(self, a, b, c=W, **k):
        return self.put(3, np.minimum(a, b), 0, np.maximum(a, b), c=c, **k)

    def span(self):
        lo, hi = np.full(3, 1e9), np.full(3, -1e9)
        for q in self.q:
            a, b = np.array(q[1:4]), np.array(q[5:8]) if q[0] else np.array(q[1:4])
            r, r2 = (0, 0) if q[0] == 3 else (q[4], q[8] if q[0] == 2 else q[4])
            lo, hi = np.minimum(lo, np.minimum(a - r, b - r2)), np.maximum(hi, np.maximum(a + r, b + r2))
        return lo, hi

    def fit(self, tall=False, turn=None, size=None):
        """-> 2 units big, standing on -1. size = the real measure in the units of the model, when it is not the whole model"""
        q = np.array(self.q, float)
        if turn is not None:
            q[:, 1:4], q[:, 5:8] = q[:, 1:4] @ turn.T, q[:, 5:8] @ turn.T
        self.q = q.tolist()
        lo, hi = self.span()
        k = 2 / (size or ((hi - lo)[2] if tall else max((hi - lo)[:2])))
        m = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
        q[:, 1:4], q[:, 5:8] = (q[:, 1:4] - m) * k, (q[:, 5:8] - m) * k
        q[:, 3] -= 1
        q[:, 7] -= 1
        q[:, 4] *= k
        q[:, 8] *= k
        self.q = q.tolist()
        return self


def molecule(atoms, bond=1.25, scale=.42, stick=.13):
    """balls and sticks from the places of the atoms (in angstrom)"""
    m, P = Model(), [np.array(a[1:], float) for a in atoms]
    for (e, *_), p in zip(atoms, P):
        m.ball(p, ATOM[e][3] * scale + .08, ATOM[e], gloss=.16)
    for i in range(len(P)):
        for j in range(i):
            if np.linalg.norm(P[i] - P[j]) < (ATOM[atoms[i][0]][3] + ATOM[atoms[j][0]][3]) * bond:
                m.stick(P[i], P[j], stick, (.60, .60, .63), gloss=.10)
    return m


def proton():
    m = Model()
    for i, c in enumerate(((.95, .08, .06), (.08, .75, .14), (.10, .22, .98))):
        a = i * 2.0944 + .5
        m.ball((.42 * math.cos(a), .30 * math.sin(a), .42 * math.sin(a) * .9), .25, c, gloss=.3, light=.30)
    rng = np.random.default_rng(4)
    for i in range(3):                                       # the gluons between the quarks
        a, b = i * 2.0944 + .5, (i + 1) * 2.0944 + .5
        p, q = np.array((.42 * math.cos(a), .30 * math.sin(a), .38 * math.sin(a))), np.array((.42 * math.cos(b), .30 * math.sin(b), .38 * math.sin(b)))
        L = [p + (q - p) * t / 16 + .05 * np.array((math.sin(t * 2.3), math.cos(t * 2.3), math.sin(t * 2.3 + i))) * (0 < t < 16) for t in range(17)]
        for u, v in zip(L, L[1:]):
            m.stick(u, v, .018, (.95, .85, .45), light=.8)
    return m, rng


def water():
    return molecule([("O", 0, 0, .1), ("H", .757, 0, -.486), ("H", -.757, 0, -.486)], scale=.62).fit()


def diamond():
    f = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)] + [(.5, .5, z) for z in (0, 1)] + [(.5, y, .5) for y in (0, 1)] + [(x, .5, .5) for x in (0, 1)] + [(.25, .25, .25), (.75, .75, .25), (.75, .25, .75), (.25, .75, .75)]
    m = Model()
    P = [np.array(p) * 3.567 for p in f]
    for i, p in enumerate(P):
        m.ball(p, .33, (.10, .34, .85) if i >= 14 else (.75, .78, .82), gloss=.25)
        for q in P[:i]:
            if np.linalg.norm(p - q) < 1.7:
                m.stick(p, q, .11, (.62, .64, .68), gloss=.15)
    for a in range(3):                                       # the edges of the cell
        for u in (0, 1):
            for v in (0, 1):
                s, e = np.insert([u, v], a, 0) * 3.567, np.insert([u, v], a, 1) * 3.567
                m.stick(s.astype(float), e.astype(float), .030, (.25, .55, .95), light=.35)
    return m.fit(turn=R.turn(0, 24, 0), size=3.567 * 1.32)


def amino():
    a = [("N", -.966, .493, 1.5), ("C", .257, .418, .692), ("C", -.094, .017, -.716), ("O", -1.056, -.682, -.923), ("C", 1.204, -.62, 1.296), ("O", .661, .439, -1.742), ("H", -1.383, -.425, 1.482), ("H", -.676, .661, 2.452), ("H", .746, 1.392, .682), ("H", 1.459, -.33, 2.316), ("H", .715, -1.594, 1.307), ("H", 2.113, -.676, .697), ("H", .435, .182, -2.647)]
    return molecule([(e, z, y, x) for e, x, y, z in a]).fit()


def salt():
    m = Model()
    for x in range(3):
        for y in range(3):
            for z in range(3):
                e = "Cl" if (x + y + z) % 2 == 0 else "Na"
                m.ball((x, y, z), .36 if e == "Cl" else .24, ATOM[e], gloss=.2)
                for d in range(3):
                    p = [x, y, z]
                    p[d] += 1
                    if p[d] < 3:
                        m.stick((x, y, z), p, .045, (.55, .55, .58))
    return m.fit(turn=R.turn(0, 24, 0), size=2 * 1.32)


def bucky():
    g, P = (1 + 5 ** .5) / 2, set()
    for base in ((0, 1, 3 * g), (1, 2 + g, 2 * g), (g, 2, 2 * g + 1)):
        for sx in (1, -1):
            for sy in (1, -1):
                for sz in (1, -1):
                    v = (base[0] * sx, base[1] * sy, base[2] * sz)
                    for k in range(3):
                        P.add(tuple(round(c, 6) + 0.0 for c in (v[k], v[(k + 1) % 3], v[(k + 2) % 3])))
    P, m = [np.array(p) for p in sorted(P)], Model()
    for i, p in enumerate(P):
        m.ball(p, .36, (.09, .10, .13), gloss=.35)
        for q in P[:i]:
            if np.linalg.norm(p - q) < 2.1:
                m.stick(p, q, .15, (.80, .55, .14), gloss=.30)
    return m.fit()


def dna():
    m, base = Model(), (((.85, .12, .10), (.10, .55, .90)), ((.95, .70, .10), (.10, .70, .25)))
    n = 21
    for s in (0, 1):
        L = [np.array((math.cos(a + s * 2.5), math.sin(a + s * 2.5), .34 * i)) for i, a in ((i, i * .5984) for i in range(n))]
        M = [(p + q) / 2 * np.array((1.03, 1.03, 1)) for p, q in zip(L, L[1:])]
        for i, p in enumerate(L):
            m.ball(p, .17, (.20, .42, .90) if s else (.85, .30, .12), gloss=.2)
            if i < n - 1:
                m.stick(p, M[i], .12, (.16, .34, .80) if s else (.78, .26, .10), gloss=.2)
                m.stick(M[i], L[i + 1], .12, (.16, .34, .80) if s else (.78, .26, .10), gloss=.2)
    for i in range(n):
        a = i * .5984
        p, q = np.array((math.cos(a), math.sin(a), .34 * i)), np.array((math.cos(a + 2.5), math.sin(a + 2.5), .34 * i))
        c = base[(i * 7 // 3) % 2]
        m.stick(p * (.9, .9, 1), (p + q) / 2, .075, c[0], gloss=.15)
        m.stick((p + q) / 2, q * (.9, .9, 1), .075, c[1], gloss=.15)
    return m.fit(size=2.34)


def protein():
    """hemoglobin: four folded chains"""
    m, rng = Model(), np.random.default_rng(11)
    for k, c in enumerate(((.80, .10, .10), (.12, .25, .80), (.85, .38, .12), (.10, .55, .62))):
        o = np.array(((-1, 1)[k % 2] * .85, (-1, 1)[k // 2] * .6, (-1, 1)[(k % 2) ^ (k // 2)] * .80))
        p, L = rng.normal(0, .6, 3), []
        v = rng.normal(0, 1, 3)
        for _ in range(44):
            v = v * .55 + rng.normal(0, .55, 3) - p * .32
            p = p + v / np.linalg.norm(v) * .55
            L.append(p + o)
        for a, b in zip(L, L[1:]):
            m.stick(a, b, .27, c, gloss=.18)
        m.ball(o, .42, (.9, .1, .05), light=.8)
    return m.fit()


def fibo(n):
    i = np.arange(n) + .5
    z, a = 1 - 2 * i / n, math.pi * (1 + 5 ** .5) * i
    p = np.sqrt(1 - z * z)
    return np.stack([p * np.cos(a), p * np.sin(a), z], 1)


def virus():
    m = Model().ball((0, 0, 0), .78, (.42, .44, .50), paint=6)
    for i, p in enumerate(fibo(64)):
        m.stick(p * .76, p * .92, .022, (.62, .10, .09))
        t = np.cross(p, (.3, .5, .8))
        t /= np.linalg.norm(t)
        u = np.cross(p, t)
        for k in range(3):
            a = k * 2.0944
            m.ball(p * .95 + (t * math.cos(a) + u * math.sin(a)) * .045, .052, (.80, .09, .07), gloss=.15)
    for p in fibo(90) @ R.turn(33, 20, 12).T:
        m.ball(p * .785, .022, (.90, .55, .16))
    return m.fit()


def phage():
    """T4, the virus that eats bacteria: head, tail, six legs"""
    m, c = Model(), (.24, .40, .78)
    R6 = [(math.cos(k * math.pi / 3), math.sin(k * math.pi / 3)) for k in range(7)]
    m.cone((0, 0, 1.55), (0, 0, 1.98), .40, .05, c, gloss=.2).cone((0, 0, 1.05), (0, 0, 1.55), .40, .40, c, gloss=.2).cone((0, 0, .78), (0, 0, 1.05), .08, .40, c, gloss=.2)
    for (x, y), (x2, y2) in zip(R6, R6[1:]):
        for a, b in (((x * .40, y * .40, 1.55), (x2 * .40, y2 * .40, 1.55)), ((x * .40, y * .40, 1.05), (x2 * .40, y2 * .40, 1.05)), ((x * .40, y * .40, 1.05), (x * .40, y * .40, 1.55)), ((x * .40, y * .40, 1.55), (0, 0, 1.98)), ((x * .40, y * .40, 1.05), (0, 0, .78))):
            m.stick(a, b, .022, (.55, .72, .98), gloss=.2)
    m.cone((0, 0, .70), (0, 0, .76), .17, .17, (.9, .6, .2))
    for i in range(13):
        m.cone((0, 0, .02 + i * .052), (0, 0, .056 + i * .052), .105, .105, (.80, .42, .14) if i % 2 else (.90, .56, .20))
    m.cone((0, 0, -.06), (0, 0, .02), .19, .19, (.5, .55, .65))
    for x, y in R6[:6]:
        k = np.array((x * .72, y * .72, .50))
        m.stick((x * .15, y * .15, 0), k, .018, (.75, .78, .85)).stick(k, (x * .98, y * .98, -.42), .018, (.75, .78, .85)).ball(k, .03, (.9, .6, .2))
    return m.fit(tall=True)


def coli():
    m = Model().stick((-.62, 0, 0), (.62, 0, 0), .36, (.22, .52, .26), paint=6, gloss=.12)
    rng = np.random.default_rng(3)
    for k in range(5):                                       # the tails
        a, p = k * 1.26 + .4, None
        for i in range(15):
            t = i / 14
            q = np.array((.90 + 1.15 * t, .20 * math.cos(a) * (1 + t) + .09 * math.sin(t * 17 + k), .20 * math.sin(a) * (1 + .6 * t) + .09 * math.cos(t * 17 + k)))
            if p is not None:
                m.stick(p, q, .017, (.45, .72, .42))
            p = q
    for p in rng.normal(0, 1, (110, 3)):                     # fine hairs
        p[0] *= .3
        u = p / np.linalg.norm(p)
        x = float(np.clip(rng.uniform(-.8, .8), -.62, .62))
        b = np.array((x, 0, 0)) + u * .35
        m.stick(b, b + u * .11, .007, (.42, .66, .40))
    return m.fit(size=1.96)


def pollen():
    m = Model().ball((0, 0, 0), .84, (.88, .56, .10), paint=6)
    for p in fibo(110):
        m.cone(p * .82, p * 1.0, .060, .006, (.95, .70, .16))
    return m.fit()


def grain():
    m, e = Model(), .93
    m.box((-e, -e, -1), (e, e, .86), (.78, .80, .84), gloss=.55)
    for a in (-e, e):
        for b in (-e, e):
            m.stick((a, b, -1), (a, b, .86), .05, (.85, .87, .9), gloss=.4).stick((a, -e, .86), (a, e, .86), .05, (.85, .87, .9), gloss=.4).stick((-e, a, .86), (e, a, .86), .05, (.85, .87, .9), gloss=.4)
    return m.fit(size=2.1)


def snow():
    m, c = Model(), (.62, .78, .95)
    for k in range(6):
        a = k * math.pi / 3
        u, n = np.array((math.sin(a), 0, math.cos(a))), np.array((math.cos(a), 0, -math.sin(a)))
        m.stick(u * 0, u, .034, c, gloss=.45, light=.10)
        for t, l in ((.20, .13), (.34, .22), (.50, .32), (.66, .24), (.80, .15), (.91, .08)):
            for s in (1, -1):
                d = (u * .5 + n * .866 * s) * l
                m.stick(u * t, u * t + d, .022, c, gloss=.45, light=.10)
                if l > .2:
                    for w in (.45, .72):
                        m.stick(u * t + d * w, u * t + d * w + u * l * .30, .014, c, gloss=.4, light=.10).stick(u * t + d * w, u * t + d * w + (d / l - u * .0) * 0 + (u * -.5 + n * .866 * s) * l * .25, .014, c, gloss=.4, light=.10)
        b = np.array((math.sin(a + math.pi / 3), 0, math.cos(a + math.pi / 3)))
        m.stick(u * .20, b * .20, .028, c, gloss=.45, light=.10).stick(u * .11, b * .11, .024, c, gloss=.45, light=.10)
    return m.fit()


def football():
    return Model().ball((0, 0, 0), 1, (.82, .82, .80), paint=3, gloss=.10).fit()


def astronaut():
    m, c, d = Model(), (.78, .78, .77), (.30, .31, .34)
    for s in (1, -1):
        m.stick((s * .13, 0, .86), (s * .15, -.02, .48), .112, c).stick((s * .15, -.02, .48), (s * .155, .01, .16), .100, c).cone((s * .15, -.02, .44), (s * .15, -.02, .50), .118, .118, d)
        m.stick((s * .155, .03, .07), (s * .165, -.13, .06), .070, (.55, .55, .56)).cone((s * .155, .01, .17), (s * .155, .01, .21), .112, .112, d)
        m.stick((s * .27, 0, 1.38), (s * .40, -.06, 1.10), .088, c).stick((s * .40, -.06, 1.10), (s * .37, -.24, .88), .076, c).ball((s * .36, -.28, .83), .074, d).cone((s * .378, -.20, .92), (s * .372, -.225, .895), .088, .088, (.75, .10, .08))
    m.stick((0, 0, 1.00), (0, 0, 1.34), .225, c).stick((-.15, 0, 1.36), (.15, 0, 1.36), .15, c).cone((0, 0, .86), (0, 0, .91), .235, .235, d)
    m.box((-.24, .13, .92), (.24, .40, 1.62), (.70, .70, .70)).box((-.14, -.27, 1.10), (.14, -.18, 1.32), (.62, .62, .63))
    for i, k in enumerate(((.8, .1, .08), (.1, .35, .8), (.85, .6, .1))):
        m.ball((-.08 + i * .08, -.275, 1.25), .018, k, light=.6)
    m.ball((0, 0, 1.66), .215, c, gloss=.1).ball((0, -.055, 1.665), .185, (.95, .56, .12), gloss=.85)
    m.cone((0, 0, 1.46), (0, 0, 1.50), .19, .19, d)
    return m.fit(tall=True)


def hubble():
    m, s = Model(), (.62, .63, .66)
    m.cone((-.95, 0, 0), (.10, 0, 0), .155, .155, s, gloss=.35, paint=4).cone((.10, 0, 0), (.90, 0, 0), .215, .215, s, gloss=.35, paint=4).cone((.90, 0, 0), (.95, 0, 0), .215, .17, GREY)
    m.cone((-.951, 0, 0), (-.945, 0, 0), .14, .14, (.01, .01, .012)).box((-1.13, -.13, .15), (-.95, .13, .17), s, gloss=.3)
    for x in (-.6, -.25, .32, .62):
        m.cone((x, 0, 0), (x + .02, 0, 0), .165 if x < 0 else .225, .165 if x < 0 else .225, (.45, .46, .5))
    for a in (1, -1):
        m.stick((-.02, a * .15, 0), (-.02, a * .34, 0), .018, GREY).box((-.50, a * .34, -.012), (.46, a * .80, .012), (.03, .06, .24), gloss=.30, paint=2)
        m.stick((.2, 0, a * .2), (.2, 0, a * .52), .010, GREY).cone((.2, 0, a * .50), (.2, 0, a * .55), .02, .10, W)
    return m.fit()


def webb():
    m = Model()
    for i in range(5):                                       # the sun shield
        z, k = -.05 * i, 1 - .035 * i
        for a, b, w in ((-.98, -.60, .22), (-.60, -.25, .40), (-.25, .25, .48), (.25, .60, .40), (.60, .98, .22)):
            m.box((a * k, -w * k, z - .004), (b * k, w * k, z + .004), (.62, .50, .66) if i == 0 else (.70, .66, .62), gloss=.45, paint=4)
    c = np.array((0, .12, .50))
    for q in range(-2, 3):
        for r in range(-2, 3):
            if abs(q + r) <= 2 and (q or r):
                p = c + np.array((.155 * (q + r / 2) * .98, 0, .134 * r)) + np.array((0, -.05 * ((q + r / 2) ** 2 + r * r) * .12, 0))
                m.cone(p, p + np.array((0, .02, 0)), .083, .083, (.98, .62, .14), gloss=.75)
    f = c + np.array((0, -.62, .0))
    for p in ((-.3, .0, .26), (.3, .0, .26), (0, 0, -.33)):
        m.stick(c + np.array(p), f, .010, DARK)
    m.cone(f, f + np.array((0, .015, 0)), .05, .05, GOLD, gloss=.5).box((-.12, .14, .02), (.12, .36, .42), GREY).box((-.14, -.14, -.42), (.14, .14, -.22), GREY)
    return m.fit()


def saturn5():
    m, k = Model(), (.03, .03, .035)
    z = lambda h: h / 110.6                                                                                     # noqa: E731
    w, c = 1 / 110.6, (.60, .60, .595)
    m.cone((0, 0, z(2)), (0, 0, z(42)), 5.03 * w, 5.03 * w, c, gloss=.12).cone((0, 0, z(42)), (0, 0, z(67)), 5.03 * w, 5.03 * w, c, gloss=.12).cone((0, 0, z(67)), (0, 0, z(72)), 5.03 * w, 3.3 * w, c).cone((0, 0, z(72)), (0, 0, z(85)), 3.3 * w, 3.3 * w, c, gloss=.12)
    m.cone((0, 0, z(85)), (0, 0, z(94)), 3.3 * w, 1.95 * w, c).cone((0, 0, z(94)), (0, 0, z(98)), 1.95 * w, 1.95 * w, (.62, .63, .66), gloss=.4).cone((0, 0, z(98)), (0, 0, z(101.5)), 1.95 * w, .35 * w, c).cone((0, 0, z(101.5)), (0, 0, z(110.6)), .33 * w, .12 * w, c)
    for a, b, r in ((14, 20, 5.08), (31, 33, 5.08), (40, 43, 5.08), (64, 66, 5.08), (72, 74, 3.36)):
        m.cone((0, 0, z(a)), (0, 0, z(b)), r * w, r * w, k)
    for i in range(4):
        a = i * math.pi / 2 + .4
        x, y = math.cos(a), math.sin(a)
        m.cone((x * 3.4 * w, y * 3.4 * w, 0), (x * 3.4 * w, y * 3.4 * w, z(4)), 1.9 * w, .8 * w, (.16, .16, .17)).cone((x * 4.7 * w, y * 4.7 * w, z(2)), (x * 4.7 * w, y * 4.7 * w, z(9)), 1.5 * w, .2 * w, c)
        m.stick((x * 5 * w, y * 5 * w, z(3)), (x * 8.6 * w, y * 8.6 * w, z(2.5)), .35 * w, k)
    return m.fit(tall=True)


def iss():
    m, s, p = Model(), (.66, .67, .70), (.55, .26, .07)
    m.box((-54, -1.6, -1.6), (54, 1.6, 1.6), (.40, .41, .44))
    for x in (-50, -37, 37, 50):
        for a in (1, -1):
            m.box((x - 5.4, a * 4, -.12), (x - .5, a * 37, .12), p, gloss=.35, paint=2).box((x + .5, a * 4, -.12), (x + 5.4, a * 37, .12), p, gloss=.35, paint=2).stick((x, 0, 0), (x, a * 37, 0), .35, GREY)
    for a, b, r in (((0, -24, -3.6), (0, 20, -3.6), 2.2), ((-9, -17, -3.6), (11, -17, -3.6), 2.2), ((0, 20, -3.6), (0, 33, -3.6), 1.7), ((0, 6, -3.6), (0, 6, -12), 2.0), ((0, -6, -3.6), (0, -6, -11), 1.9)):
        m.cone(a, b, r, r, s, gloss=.25, paint=4)
    for x in (-18, 18):
        for k in (-4, 0, 4):
            m.box((x + k - 1.7, 3, -3), (x + k + 1.7, 24, -2.8), (.80, .80, .80))
    for a in (1, -1):
        m.box((a * 2, 26, -3.7), (a * 15, 29, -3.5), (.05, .09, .28), gloss=.3, paint=2)
    return m.fit(size=109)


def pyramid():
    m, n, b, h = Model(), 30, 115.2, 138.5
    for i in range(n):
        a, z = b * (1 - i / n), h * i / n
        m.box((-a, -a, z), (a, a, z + h / n), (.62, .46, .27), paint=5)
    return m.fit(tall=True, turn=None)


def eiffel():
    m, c = Model(), (.34, .20, .10)
    half = lambda z: 62 * math.exp(-z / 82) + 1.6                                                                # noqa: E731
    Z = [0, 18, 38, 57, 76, 96, 115, 140, 165, 190, 215, 240, 262, 276]
    for a, b in zip(Z, Z[1:]):
        p, q = half(a), half(b)
        w, t = (.20 if a < 115 else 0), max(.55, 2.0 - a / 130)
        for sx in (1, -1):
            for sy in (1, -1):
                m.stick((sx * p, sy * p, a), (sx * q, sy * q, b), t, c)
                if a < 115:                                  # four legs, each with four edges and crosses
                    i, j = p * (1 - 2 * w) if a < 57 else p * .45, q * (1 - 2 * w) if b < 58 else q * .45
                    m.stick((sx * i, sy * p, a), (sx * j, sy * q, b), t * .8, c).stick((sx * p, sy * i, a), (sx * q, sy * j, b), t * .8, c)
                    m.stick((sx * i, sy * p, a), (sx * q, sy * q, b), t * .5, c).stick((sx * p, sy * p, a), (sx * j, sy * q, b), t * .5, c).stick((sx * p, sy * i, a), (sx * q, sy * q, b), t * .5, c).stick((sx * p, sy * p, a), (sx * q, sy * j, b), t * .5, c)
        if a >= 115:
            for s in (1, -1):
                m.stick((-p, s * p, a), (q, s * q, b), t * .5, c).stick((p, s * p, a), (-q, s * q, b), t * .5, c).stick((s * p, -p, a), (s * q, q, b), t * .5, c).stick((s * p, p, a), (s * q, -q, b), t * .5, c)
    for z, k in ((57, 1.16), (115, 1.22), (276, 2.2)):
        e = half(z) * k
        m.box((-e, -e, z - 2), (e, e, z + 2.5), (.40, .25, .13))
    for s in (1, -1):                                        # the arches
        L = [(half(20 + 32 * math.sin(t)) * .98 * s, 38 * math.cos(t), 14 + 36 * math.sin(t)) for t in np.linspace(.0, math.pi, 13)]
        for a, b in zip(L, L[1:]):
            m.stick(a, b, 1.1, c).stick((a[1], a[0], a[2]), (b[1], b[0], b[2]), 1.1, c)
    m.stick((0, 0, 276), (0, 0, 300), 2.2, c).stick((0, 0, 300), (0, 0, 330), .8, c)
    return m.fit(tall=True)


def burj():
    m, c = Model(), (.16, .20, .26)
    wing = [(0, 585, 11.5)]
    for k in range(3):
        for j in range(4):
            wing.append((k + 1, (545, 420, 290, 150)[j] - k * 42, j))
    m.cone((0, 0, 0), (0, 0, 585), 12, 11, c, gloss=.35, paint=1)
    for k, h, j in wing[1:]:
        a = (k - 1) * 2.0944 + .5
        d = 11 + j * 11.5
        x, y = math.cos(a) * d, math.sin(a) * d
        m.cone((x, y, 0), (x, y, h), 9.6, 9.0, c, gloss=.35, paint=1).cone((x, y, h), (x, y, h + 3), 9.2, 8.6, (.34, .37, .42), gloss=.3)
    for z0, z1, r in ((585, 640, 8.6), (640, 690, 6.2), (690, 740, 4.0), (740, 790, 2.2), (790, 828, 1.0)):
        m.cone((0, 0, z0), (0, 0, z1), r, r * .9, (.34, .38, .44), gloss=.45)
    return m.fit(tall=True)


def shape(k, color=(1, 1, 1), seed=0.0):
    return dict(shape=k, color=color, seed=seed)


C = {}                                                       # ready models


def clusters(m, n=3):
    """parts -> a tree of rows, each with a ball around its parts: a ray that misses a ball skips everything in it"""
    q = np.array(m.q, float)
    mid = np.where(q[:, :1] > 0, (q[:, 1:4] + q[:, 5:8]) / 2, q[:, 1:4])
    out, rows = [], []

    def row(i, leaf):
        p = q[i]
        pts, rad = np.concatenate([p[:, 1:4], np.where(p[:, :1] > 0, p[:, 5:8], p[:, 1:4])]), np.concatenate([p[:, 4], np.where(p[:, 0] == 2, p[:, 8], p[:, 4])])
        c, box = (pts.min(0) + pts.max(0)) / 2, p[:, 0] == 3
        r = (np.linalg.norm(pts - c, axis=1) + rad).max()
        if box.any():
            r = max(r, np.linalg.norm(np.maximum(abs(p[box, 1:4] - c), abs(p[box, 5:8] - c)), axis=1).max())
        g = np.zeros(R.NG)
        g[13:16], g[16], g[19] = c, r * 1.001 + 1e-6, 0 if leaf else -1
        rows.append(g)
        return g

    def tree(i):
        if len(i) <= n:
            at = sum(map(len, out))
            row(i, True)[17:19] = at, at + len(i)
            out.append(q[i])
            return
        g, k = row(i, False), len(rows)
        j = i[np.argsort(mid[i, int(np.argmax(np.ptp(mid[i], axis=0)))], kind="stable")]
        tree(j[:len(j) // 2])
        tree(j[len(j) // 2:])
        g[18] = len(rows) - k + 1                            # so many rows are skipped when the ball is missed
    tree(np.arange(len(q)))
    return np.array(rows), np.concatenate(out)


def model(key):
    if D.A[key].get("light"):                                # a photo or a cloud of points: see glow.py
        D.A[key]["tip"] = 1.0
        return None
    if key not in C:
        t = D.A[key]
        rows, parts = np.zeros((0, R.NG)), np.zeros((0, R.NP))
        if t.get("make"):
            m = t["make"]()
            rows, parts = clusters(m[0] if isinstance(m, tuple) else m)
        for s in t.get("shapes", ()):
            g = np.zeros(R.NG)
            g[16], g[19], g[21], g[22:25], g[25] = 1.75 if s["shape"] == 4 else 1.25, s["shape"], s.get("power", 1.0), s["color"], s["seed"]
            rows = np.concatenate([rows, g[None]])
        top, lie = 1.0, t.get("lie", np.eye(3))
        if len(parts):                                       # lying or tilted things stand on the floor too
            p = parts
            box = p[:, 0] == 3
            a, b = p[:, 1:4] @ lie.T, np.where(p[:, :1] > 0, p[:, 5:8], p[:, 1:4]) @ lie.T
            ra, rb = p[:, 4] * (1 - box), np.where(p[:, 0] == 2, p[:, 8], p[:, 4]) * (1 - box)
            lo, hi = np.minimum(a[:, 2] - ra, b[:, 2] - rb), np.maximum(a[:, 2] + ra, b[:, 2] + rb)
            if box.any():
                e = (abs(p[box, 5:8] - p[box, 1:4]) / 2) @ abs(lie[2])
                m = (a[box, 2] + b[box, 2]) / 2
                lo[box], hi[box] = m - e, m + e
            d, top = -1 - lo.min(), hi.max() - 1 - lo.min()
            if not t.get("shapes"):
                v = lie.T @ np.array((0, 0, d))
                rows[:, 13:16] += v
                parts = parts.copy()
                parts[:, 1:4] += v
                parts[p[:, 0] > 0, 5:8] += v
        elif rows[0, 19] in (2, 3, 5, 6, 7):                          # rocks: as wide as they should be, and on the floor
            lo, hi, w = R.edges(int(rows[0, 19]), float(rows[0, 25]))
            rows[0, 26], rows[0, 27] = 1 / w, -1 - lo / w
            top = (hi - lo) / w - 1
        elif rows[0, 19] == 4:                               # the top of the mountain is exactly 2 units high
            k = 2 / (1 - R._sdf(4.0, 0.0, 0.0, 0.0, float(rows[0, 25])) / .38)
            rows[0, 26], rows[0, 27] = k, k - 1
        if t["shapes"] and not (len(rows) == 1 and rows[0, 19] in (2, 3, 5, 6, 7)):
            top = .75 if rows[-1, 19] in (51, 55, 56, 58, 59, 60) else 1.0
        t["tip"] = top
        C[key] = rows, parts
    return C[key]


def place(key, pos, r, spin=0.0, time=0.0):
    """-> one entry for the list of balls of a picture"""
    g, q = model(key)
    g, t = g.copy(), D.A[key]
    w = spin * t.get("turns", 1.0) if t.get("turns", 1.0) > .45 else 24 * math.sin(math.radians(spin * 1.1))      # things with a front only swing a little
    rot = R.turn(0, t.get("face", 0) + w, 0) @ t.get("lie", np.eye(3))
    g[:, 0:3], g[:, 3], g[:, 4:13], g[:, 20] = pos, r, rot.reshape(-1), time
    if len(g) == 1 and g[0, 26]:
        g[0, 2] += r * g[0, 27]
        g[0, 3] *= g[0, 26]
    return "model", (g, q)


def add(key, name, tag, m, make=None, shapes=(), wide=1.0, top=None, see=1.0, tall=False, about=False, tex="", **k):
    """m = metres. wide = half width on the floor, top = height, both in half sizes; see = how much room it needs in the picture"""
    D.add(key, name, "thing", tag, m / 1000, tex, make=make, shapes=shapes, about=about, tall=tall, see=see, wide=wide, top=top, **k)


LY = 9.4607e15
cloud = lambda k, p=1.0, seed=0.0: dict(shape=k, color=(1, 1, 1), seed=seed, power=p)                            # noqa: E731
add("proton", "Proton", "Heart of every atom", 1.68e-15, lambda: proton()[0], (cloud(50, .22),), turns=1.5)
add("hydrogen", "Hydrogen Atom", "Lightest atom", 1.06e-10, lambda: Model().ball((0, 0, 0), .035, (1, .5, .2), light=3.0), (cloud(50, .85),))
add("water", "Water Molecule", "H2O", 2.8e-10, water, about=True)
add("diamond", "Diamond Crystal", "Pure carbon", 3.567e-10, diamond, wide=1.1, turns=.5)
add("amino", "Amino Acid", "Building block of life", 5e-10, amino, about=True)
add("salt", "Salt Crystal", "Sodium and chlorine", 5.64e-10, salt, wide=1.1, turns=.5)
add("bucky", "Buckyball", "60 carbon atoms", 7.1e-10, bucky)
add("dna", "DNA", "Code of life", 2e-9, dna, see=3.0, turns=1.5)
add("protein", "Hemoglobin", "Carries oxygen in blood", 5.5e-9, protein, about=True)
add("virus", "Coronavirus", "Virus", 1e-7, virus, about=True)
add("phage", "Bacteriophage", "Hunts bacteria", 2e-7, phage, about=True, tall=True)
add("coli", "E. coli", "Bacterium", 2e-6, coli, about=True, wide=1.9, turns=.15, face=-14, see=1.25)
add("blood", "Red Blood Cell", "Carries oxygen", 8e-6, None, (shape(1),), about=True, lie=R.turn(0, 0, 58), turns=.6)
add("pollen", "Pollen Grain", "From a flower", 3e-5, pollen, about=True)
add("grain", "Grain of Salt", "From the kitchen", 3e-4, grain, about=True, wide=1.1, face=24, turns=.4)
add("snow", "Snowflake", "Six arms", 4e-3, snow, about=True, turns=.35)
add("football", "Football", "Soccer ball", .22, football, tex="")
add("astronaut", "Astronaut", "In a space suit", 1.9, astronaut, about=True, tall=True, wide=.5, face=12, turns=.3)
add("hubble", "Hubble Telescope", "In space since 1990", 13.2, hubble, turns=.25, lie=R.turn(0, 0, 30) @ R.turn(0, 14, 0))
add("webb", "Webb Telescope", "Gold mirror", 21.2, webb, turns=.25, lie=R.turn(0, 24, -5))
add("iss", "Space Station", "ISS", 109, iss, turns=.2, lie=R.turn(0, 0, -50) @ R.turn(0, 14, 0))
add("saturn5", "Saturn V", "Moon rocket", 110.6, saturn5, tall=True, wide=.2)
add("pyramid", "Great Pyramid", "4,500 years old", 138.5, pyramid, tall=True, wide=2.3, see=1.1, face=28, turns=.25)
add("eiffel", "Eiffel Tower", "Paris", 330, eiffel, tall=True, wide=.5, face=30, turns=.3)
add("burj", "Burj Khalifa", "Tallest building", 828, burj, tall=True, wide=.2)
add("comet67p", "Comet 67P", "Visited by Rosetta", 3400, None, (shape(3, (.24, .22, .20), 2.0),), about=True, wide=1.1, turns=.5)
add("everest", "Mount Everest", "Highest mountain", 8849, None, (shape(4, seed=3.0),), tall=True, wide=1.7, see=1.05, turns=.25)
add("chicxulub", "Dinosaur Asteroid", "Hit Earth 66 million years ago", 10000, None, (shape(2, (.20, .15, .11), 5.0),), about=True, wide=1.05, turns=.6)
ROCK = ["chelyabinsk", "dimorphos", "itokawa", "apophis", "bennu", "didymos", "ryugu", "toutatis", "phaethon", "eros", "ida", "mathilde", "lutetia", "juno", "psyche", "hygiea", "pallas"]     # sizes: JPL Small-Body Database; Dimorphos: ESA Hera; Chelyabinsk: JPL
for key_, name_, tag_, m_, sh_, col_, seed_, k_ in (("chelyabinsk", "Chelyabinsk Asteroid", "Exploded over Russia in 2013", 19, 2, (.26, .21, .17), 8.0, {}), ("dimorphos", "Dimorphos", "Hit by a NASA spacecraft in 2022", 151, 5, (.34, .31, .27), 3.0, {}),
                                                    ("itokawa", "Itokawa", "First asteroid sample", 330, 6, (.36, .29, .22), 1.0, {}), ("apophis", "Apophis", "Passes Earth in 2029", 340, 3, (.34, .25, .18), 6.0, {}), ("bennu", "Bennu", "Visited by OSIRIS-REx", 484, 5, (.17, .175, .19), 1.0, {}),
                                                    ("didymos", "Didymos", "Has its own moon", 780, 5, (.31, .28, .25), 9.0, {}), ("ryugu", "Ryugu", "Visited by Hayabusa2", 896, 5, (.15, .15, .155), 5.0, {}), ("toutatis", "Toutatis", "Tumbles slowly", 2450, 3, (.38, .31, .25), 11.0, {}),
                                                    ("phaethon", "Phaethon", "Parent of the Geminids", 6250, 5, (.16, .19, .23), 7.0, {}), ("eros", "Eros", "First asteroid orbited", 16840, 6, (.42, .31, .21), 4.0, {}), ("ida", "Ida", "Has a small moon", 32000, 6, (.36, .31, .27), 13.0, {}), ("mathilde", "Mathilde", "Dark as coal", 52800, 7, (.13, .125, .12), 14.0, {}), ("lutetia", "Lutetia", "Visited by Rosetta", 98000, 2, (.33, .32, .31), 17.0, {}), ("juno", "Juno", "Third discovered", 246596, 7, (.40, .34, .28), 2.0, {}),
                                                    ("psyche", "Psyche", "Rich in metal", 222000, 7, (.38, .36, .34), 5.0, {}), ("hygiea", "Hygiea", "Dark and round", 407120, 7, (.19, .18, .175), 8.0, {}), ("pallas", "Pallas", "Full of craters", 513000, 7, (.33, .34, .36), 11.0, {})):
    add(key_, name_, tag_, m_, None, (shape(sh_, col_, seed_),), about=True, wide=1.05, turns=.5, **k_)
add("solar", "Solar System", "Orbit of Neptune", 9.0e12, lambda: Model().ball((0, 0, 0), .012, (1, .8, .4), light=6.0), (cloud(55),), lie=R.turn(0, 0, 24), turns=.2)
add("crab", "Crab Nebula", "Exploded star", 11 * LY, None, (cloud(52, 1.5, 3.0),), about=True, turns=.3)
add("orion", "Orion Nebula", "Where stars are born", 24 * LY, None, (cloud(52, 1.5, 14.0),), about=True, turns=.3)
add("milkyway", "Milky Way", "Our galaxy", 100000 * LY, None, (cloud(51, 1.0, 1.0),), about=True, lie=R.turn(0, 0, 36), turns=.5, see=.85)
add("andromeda", "Andromeda Galaxy", "Our big neighbor", 152000 * LY, None, (cloud(51, 1.0, 9.0),), about=True, lie=R.turn(14, 0, 30), turns=.5, see=.85)
add("universe", "Observable Universe", "Everything we can see", 93e9 * LY, None, (cloud(53),), about=True, turns=.4)
THINGS = [k for k, q in D.A.items() if q["kind"] == "thing"]
# the long way from the smallest to the largest
LADDER = ["proton", "hydrogen", "water", "diamond", "amino", "salt", "bucky", "dna", "protein", "virus", "phage", "coli", "blood", "pollen", "grain", "snow", "football", "astronaut", "hubble", "webb", "iss", "saturn5", "pyramid", "eiffel", "burj", "comet67p", "everest", "chicxulub",
          "mimas", "ceres", "moon", "mars", "earth", "neptune", "saturn", "jupiter", "proxima", "sun", "sirius", "rigel", "betelgeuse", "stephenson", "ton618", "solar", "crab", "orion", "milkyway", "andromeda", "universe"]
LADDER.sort(key=lambda k: D.A[k]["km"])


def size(q):
    """the true size in the unit that fits"""
    m, pre = q["km"] * 1000, "~" if q.get("about") else ""
    for lim, unit, name in ((1e-12, 1e-15, "fm"), (1e-9, 1e-12, "pm"), (1e-6, 1e-9, "nm"), (1e-3, 1e-6, "µm"), (1e-2, 1e-3, "mm"), (1, 1e-2, "cm"), (1e4 if q.get("tall") else 1000, 1, "m"), (9.4e14, 1000, "km")):
        if m < lim * .99999:
            v = m / unit
            if unit == 1000 and v >= 1e6:
                return D.big0(q)
            t = f"{v:,.0f}" if v >= 99.5 or abs(v - round(v)) < .005 else f"{v:,.1f}"
            return f"{pre}{t} {name}"
    v = m / LY
    n = lambda x: f"{x:,.1f}".removesuffix(".0") if x < 99.5 else f"{x:,.0f}"                                  # noqa: E731
    return pre + (f"{v / 1e9:,.0f} billion" if v >= 1e9 else f"{n(v / 1e6)} million" if v >= 1e6 else n(v) if v >= .1 else f"{v:,.2f}") + (" light-year" if n(v) == "1" else " light-years")


if not hasattr(D, "big0"):
    D.big0, D.big = D.big, lambda q: size(q) if q["kind"] == "thing" else D.big0(q)
