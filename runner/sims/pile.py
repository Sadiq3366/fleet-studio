"""Fast piles of thousands of balls inside ANY container shape (used by the "fill the whole box" simulations).

Vessel = a closed outline turned into a signed distance field, so jars, hearts, stars or hourglasses all work the same
and nothing can leak out. Pile = the balls. Bodies (Disc, Bar) are moving machines inside the vessel.
"""
import math

import cv2
import numpy as np
from scipy.spatial import cKDTree


# ---------------------------------------------------------------- container outlines (y points down, radius ~ 400)
def _arc(cx, cy, rx, ry, a0, a1, n=40):
    a = np.radians(np.linspace(a0, a1, n))
    return np.stack([cx + rx * np.cos(a), cy + ry * np.sin(a)], 1)


def _round(x0, y0, x1, y1, r):
    return np.vstack([_arc(x1 - r, y0 + r, r, r, -90, 0, 12), _arc(x1 - r, y1 - r, r, r, 0, 90, 12),
                      _arc(x0 + r, y1 - r, r, r, 90, 180, 12), _arc(x0 + r, y0 + r, r, r, 180, 270, 12)])


def outline(name):
    if name == "box":
        return _round(-385, -385, 385, 385, 6)
    if name == "circle":
        return _arc(0, 0, 398, 398, 0, 360, 160)[:-1]
    if name == "hexagon":
        return _arc(0, 0, 400, 400, 0, 360, 7)[:-1]
    if name == "octagon":
        return _arc(0, 0, 402, 402, 22.5, 382.5, 9)[:-1]
    if name == "triangle":
        return np.array([(0, -395), (425, 375), (-425, 375)], float)
    if name == "diamond":
        return np.array([(0, -400), (400, 0), (0, 400), (-400, 0)], float)
    if name == "jar":
        return np.vstack([[(-210, -395), (210, -395), (210, -330)], _arc(280, -230, 85, 90, -90, 0, 12),
                          _arc(305, 325, 60, 65, 0, 90, 10), _arc(-305, 325, 60, 65, 90, 180, 10),
                          _arc(-280, -230, 85, 90, 180, 270, 12), [(-210, -330)]])
    if name == "bulb":
        return np.vstack([_arc(0, -80, 318, 318, 130, 410, 90), [(115, 270), (115, 395), (-115, 395), (-115, 270)]])
    if name == "bottle":
        return np.vstack([[(-85, -398), (85, -398), (85, -220)], _arc(130, -20, 140, 170, -70, 0, 14),
                          _arc(225, 350, 45, 45, 0, 90, 8), _arc(-225, 350, 45, 45, 90, 180, 8),
                          _arc(-130, -20, 140, 170, 180, 250, 14), [(-85, -220)]])
    if name == "heart":
        t = np.linspace(0, 2 * math.pi, 160, endpoint=False)
        x = 16 * np.sin(t) ** 3
        y = -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
        return np.stack([x * 25.5, y * 25.5 - 55], 1)
    if name == "star":
        a = np.radians(np.arange(10) * 36 - 90)
        r = np.where(np.arange(10) % 2 == 0, 425, 235)
        return np.stack([r * np.cos(a), r * np.sin(a) + 25], 1)
    if name == "hourglass":
        n = 26
        top = [(-300, -392), (300, -392)]
        right = [(300 - (300 - 42) * (0.5 - 0.5 * math.cos(math.pi * k / n)), -330 + 330 * k / n) for k in range(n + 1)]
        rl = [(x, -y) for x, y in right[::-1]][1:]
        r = right + rl
        return np.array(top + r + [(300, 392), (-300, 392)] + [(-x, y) for x, y in r[::-1]], float)
    if name == "funnel":
        return np.array([(-420, -385), (420, -385), (95, 190), (95, 395), (-95, 395), (-95, 190)], float)
    if name == "pot":
        return np.vstack([[(-370, -390), (370, -390)], _arc(250, 265, 120, 120, 0, 90, 14),
                          _arc(-250, 265, 120, 120, 90, 180, 14)])
    raise KeyError(name)


class Vessel:
    H = 470                                                     # half size of the grid, one cell = one unit

    def __init__(self, name_or_pts, e=0.5):
        self.name = name_or_pts if isinstance(name_or_pts, str) else "custom"
        self.pts = np.asarray(outline(name_or_pts) if isinstance(name_or_pts, str) else name_or_pts, float)
        self.e = e
        n = 2 * self.H
        m = np.zeros((n, n), np.uint8)
        cv2.fillPoly(m, [np.round((self.pts + self.H) * 16).astype(np.int32)], 255, cv2.LINE_8, 4)
        di = cv2.distanceTransform(m, cv2.DIST_L2, 5)
        do = cv2.distanceTransform(255 - m, cv2.DIST_L2, 5)
        self.mask = m > 0
        self.sd = cv2.GaussianBlur(np.where(self.mask, di - 0.5, 0.5 - do).astype(np.float32), (0, 0), 1.5)
        self.gy, self.gx = np.gradient(cv2.GaussianBlur(self.sd, (0, 0), 2.0))
        self.area = float(self.mask.sum())
        self.need = cv2.resize((self.sd > 4).astype(np.uint8), (n // 4, n // 4), interpolation=cv2.INTER_NEAREST) > 0

    def at(self, x):
        i = np.clip((x[:, 0] + self.H).astype(int), 0, 2 * self.H - 1)
        j = np.clip((x[:, 1] + self.H).astype(int), 0, 2 * self.H - 1)
        return self.sd[j, i], np.stack([self.gx[j, i], self.gy[j, i]], 1)

    def touch(self, x, r):
        d, g = self.at(x)
        m = np.nonzero(d < r)[0]
        if not len(m):
            return m, None, None
        n = g[m] / (np.linalg.norm(g[m], axis=1)[:, None] + 1e-6)
        return m, n, r[m] - d[m]

    def full(self, x, r):
        """0..1: part of the container that is covered by balls (the little gaps between touching balls count as covered)."""
        g = np.zeros(self.need.shape, np.uint8)
        p = np.round((np.asarray(x) + self.H) * 4).astype(int).tolist()               # 1/16 of a 4-unit cell
        q = np.round((np.asarray(r) * 1.22 + 1) * 4).astype(int).tolist()
        for c, k in zip(p, q):
            cv2.circle(g, (c[0], c[1]), k, 1, -1, cv2.LINE_8, 4)
        return float(g[self.need].mean()) if len(p) else 0.0


# ---------------------------------------------------------------- machines inside the vessel
class Disc:
    """round machine part; spins with omega (rad/s), moves with vel."""

    def __init__(self, c, R, omega=0.0, kick=0.0):
        self.c, self.R, self.omega, self.kick = np.array(c, float), float(R), omega, kick
        self.vel, self.angle = np.zeros(2), 0.0

    def update(self, dt):
        self.c += self.vel * dt
        self.angle += self.omega * dt

    def touch(self, x, r):
        d = x - self.c
        q = np.hypot(d[:, 0], d[:, 1]) + 1e-9
        m = np.nonzero(q < r + self.R)[0]
        n = d[m] / q[m, None]
        tang = np.stack([-n[:, 1], n[:, 0]], 1) * self.omega * self.R * 0.35
        return m, n, r[m] + self.R - q[m], self.vel + tang


class Bar:
    """capsule from a to b."""

    def __init__(self, a, b, th=20, kick=0.0):
        self.a, self.b, self.th, self.kick = np.array(a, float), np.array(b, float), th, kick
        self.vel = np.zeros(2)

    def update(self, dt):
        self.a += self.vel * dt
        self.b += self.vel * dt

    def touch(self, x, r):
        ab = self.b - self.a
        t = np.clip(((x - self.a) @ ab) / (ab @ ab + 1e-9), 0, 1)
        d = x - (self.a + t[:, None] * ab)
        q = np.hypot(d[:, 0], d[:, 1]) + 1e-9
        m = np.nonzero(q < r + self.th / 2)[0]
        return m, d[m] / q[m, None], r[m] + self.th / 2 - q[m], np.broadcast_to(self.vel, (len(m), 2))


# ---------------------------------------------------------------- the balls
class Pile:
    def __init__(self, vessel, gravity=(0, 800), e=0.5, vmax=1300.0, iters=4, collide=True):
        self.vessel, self.g, self.e = vessel, np.array(gravity, float), e
        self.vmax, self.iters, self.collide = vmax, iters, collide
        self.min_speed = 0.0
        self.bodies = []
        self.x, self.v, self.r = np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)
        self.col, self.tag, self.cool = np.zeros((0, 3), np.uint8), np.zeros(0, int), np.zeros(0)
        self.pairs = np.zeros((0, 2), int)
        self.buoy = 0.12                                       # weight left inside a pile: deep piles stay round balls
        self.nc = np.zeros(0)
        self.calm = 2.5                                        # drag inside a pile: it settles instead of boiling

    def __len__(self):
        return len(self.r)

    def add(self, x, v, r, col, tag=0, cool=0.0):
        x = np.atleast_2d(np.asarray(x, float))
        n = len(x)
        B = np.broadcast_to
        self.x = np.vstack([self.x, x])
        self.v = np.vstack([self.v, B(np.asarray(v, float), (n, 2))])
        self.r = np.concatenate([self.r, B(np.asarray(r, float), (n,))])
        self.col = np.vstack([self.col, B(np.asarray(col, np.uint8), (n, 3))])
        self.tag = np.concatenate([self.tag, B(np.asarray(tag, int), (n,))])
        self.cool = np.concatenate([self.cool, B(np.asarray(cool, float), (n,))])
        return np.arange(len(self.r) - n, len(self.r))

    def keep(self, m):
        self.x, self.v, self.r, self.col = self.x[m], self.v[m], self.r[m], self.col[m]
        self.tag, self.cool = self.tag[m], self.cool[m]
        self.pairs = np.zeros((0, 2), int)
        self.nc = np.zeros(0)

    def _bounce(self, m, n, wv, e):
        rel = self.v[m] - wv
        vn = (rel * n).sum(1)
        imp = np.where(vn < 0, -vn, 0.0)
        self.v[m] += ((1 + e) * imp)[:, None] * n
        return imp

    def step(self, dt):
        """-> [(body or None for the container, ball indices, impact speed)]"""
        N = len(self.r)
        for b in self.bodies:
            b.update(dt)
        if not N:
            return []
        w = np.where(self.nc >= 3, self.buoy, 1.0) if len(self.nc) == N else 1.0
        self.v += self.g * dt * (w[:, None] if N == len(self.nc) else 1.0)
        sp = np.hypot(self.v[:, 0], self.v[:, 1]) + 1e-9
        if self.min_speed:
            self.v *= np.where(sp < self.min_speed, 1 + 3 * dt, 1.0)[:, None]
        self.v *= np.minimum(1.0, self.vmax / sp)[:, None]
        self.x += self.v * dt
        self.cool -= dt
        i = j = None
        if self.collide and N > 1:
            pr = cKDTree(self.x).query_pairs(2.06 * float(self.r.max()), output_type="ndarray")
            if len(pr):
                i, j = pr[:, 0], pr[:, 1]
                d = self.x[j] - self.x[i]
                near = (d * d).sum(1) < (1.12 * (self.r[i] + self.r[j])) ** 2
                i, j = i[near], j[near]
        hits = []
        touching = np.zeros(N)
        for it in range(self.iters):
            if i is not None and len(i):
                d = self.x[j] - self.x[i]
                q = np.hypot(d[:, 0], d[:, 1]) + 1e-9
                rs = self.r[i] + self.r[j]
                c = np.nonzero(q < rs)[0]
                if len(c):
                    ii, jj = i[c], j[c]
                    n = d[c] / q[c, None]
                    mi, mj = self.r[ii] ** 2, self.r[jj] ** 2
                    o = (rs[c] - q[c]) * 0.85 / (mi + mj)
                    for ax in (0, 1):
                        self.x[:, ax] += (np.bincount(jj, n[:, ax] * o * mi, N) - np.bincount(ii, n[:, ax] * o * mj, N))
                    if it == 0:
                        self.pairs = np.stack([ii, jj], 1)
                        touching = np.bincount(ii, minlength=N) + np.bincount(jj, minlength=N)
                        vr = ((self.v[jj] - self.v[ii]) * n).sum(1)
                        J = np.where(vr < 0, -(1 + self.e) * vr / (mi + mj), 0.0)
                        share = 1.0 / np.maximum(1, np.maximum(touching[ii], touching[jj]) / 2)
                        for ax in (0, 1):
                            self.v[:, ax] += (np.bincount(jj, n[:, ax] * J * mi * share, N) -
                                              np.bincount(ii, n[:, ax] * J * mj * share, N))
            for b in self.bodies:
                m, n, dep, wv = b.touch(self.x, self.r)
                if len(m):
                    self.x[m] += n * dep[:, None]
                    if it == 0:
                        imp = self._bounce(m, n, wv, self.e)
                        if b.kick:
                            self.v[m] += n * b.kick
                        hits.append((b, m, imp))
            m, n, dep = self.vessel.touch(self.x, self.r)
            if len(m):
                self.x[m] += n * dep[:, None]
                if it == 0:
                    imp = self._bounce(m, n, 0.0, self.vessel.e)
                    hits.append((None, m, imp))
        self.nc = touching
        if self.calm:
            self.v *= np.where(touching >= 3, max(0.0, 1 - self.calm * dt), 1.0)[:, None]
        return hits
