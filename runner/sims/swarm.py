"""Physics of the challenge videos: thousands of balls in an arena of any shape, moving machines, everything numba-fast.

One world unit = one pixel of a 1920x1080 picture. (0, 0) is the middle of the arena, y points down.
"""
import math

import cv2
import numpy as np
from numba import njit

FPS = 60
SUB = 8
GX, GY = 700, 560                                            # half size of the wall map


@njit(cache=True)
def _pairs(x, r, n, rc, head, nxt, cell, out):
    nx, ny = int(2 * GX / rc) + 1, int(2 * GY / rc) + 1
    head[:nx * ny] = -1
    for i in range(n - 1, -1, -1):
        c = min(ny - 1, max(0, int((x[i, 1] + GY) / rc))) * nx + min(nx - 1, max(0, int((x[i, 0] + GX) / rc)))
        cell[i] = c
        nxt[i] = head[c]
        head[c] = i
    k = 0
    for cy in range(ny - 1, -1, -1):                         # from the floor upwards: piles settle faster
        for cx in range(nx):
            i = head[cy * nx + cx]
            while i >= 0:
                j = nxt[i]
                while j >= 0:
                    a, b, s = x[i, 0] - x[j, 0], x[i, 1] - x[j, 1], r[i] + r[j]
                    if a * a + b * b < s * s and k < len(out):
                        out[k, 0], out[k, 1] = i, j
                        k += 1
                    j = nxt[j]
                for dx, dy in ((1, 0), (-1, 1), (0, 1), (1, 1)):
                    ex, ey = cx + dx, cy + dy
                    if ex < 0 or ex >= nx or ey >= ny:
                        continue
                    j = head[ey * nx + ex]
                    while j >= 0:
                        a, b, s = x[i, 0] - x[j, 0], x[i, 1] - x[j, 1], r[i] + r[j]
                        if a * a + b * b < s * s and k < len(out):
                            out[k, 0], out[k, 1] = i, j
                            k += 1
                        j = nxt[j]
                i = nxt[i]
    return k


@njit(cache=True)
def _sd(g, x, y):
    """distance to the wall (positive inside) and the direction away from it"""
    u, w = min(2 * GX - 2.001, max(1.0, x + GX)), min(2 * GY - 2.001, max(1.0, y + GY))
    i, j = int(u), int(w)
    a, b = u - i, w - j
    p, q, s, t = g[j, i], g[j, i + 1], g[j + 1, i], g[j + 1, i + 1]
    d = (p * (1 - a) + q * a) * (1 - b) + (s * (1 - a) + t * a) * b
    dx = (q - p) * (1 - b) + (t - s) * b
    dy = (s - p) * (1 - a) + (t - q) * a
    m = math.sqrt(dx * dx + dy * dy) + 1e-9
    return d, dx / m, dy / m


@njit(cache=True)
def _step(x, v, r, m, n, g, pull, drag, wall, turn, seg, sv, solid, ew, eb, dt, head, nxt, cell, buf, hs, hw, hb):
    """one picture. hs / hw / hb: how hard a ball met a machine / the wall / another ball. turn = the arena itself turns (rad/s)"""
    h = dt / SUB
    q = np.empty((n, 2))
    pre = np.empty((n, 2))
    rm = 0.0
    for i in range(n):
        rm = max(rm, r[i])
        hs[i] = hw[i] = hb[i] = 0
    top = 0.85 * rm / h
    for s in range(SUB):
        for i in range(n):
            ax, ay = g[0], g[1]
            if pull != 0:
                d = math.sqrt(x[i, 0] ** 2 + x[i, 1] ** 2) + 12
                ax -= pull * x[i, 0] / d
                ay -= pull * x[i, 1] / d
            k = 1 - drag * h
            v[i, 0] = (v[i, 0] + ax * h) * k
            v[i, 1] = (v[i, 1] + ay * h) * k
            sp = math.sqrt(v[i, 0] ** 2 + v[i, 1] ** 2)
            if sp > top:
                v[i, 0] *= top / sp
                v[i, 1] *= top / sp
            pre[i] = v[i]
            q[i] = x[i]
            x[i, 0] += v[i, 0] * h
            x[i, 1] += v[i, 1] * h
        np_ = _pairs(x, r, n, 2.02 * rm, head, nxt, cell, buf)
        for k in range(np_):
            i, j = buf[k, 0], buf[k, 1]
            a, b, R = x[i, 0] - x[j, 0], x[i, 1] - x[j, 1], r[i] + r[j]
            d = math.sqrt(a * a + b * b)
            if d >= R:
                continue
            if d < 1e-6:
                a, b, d = 1.0, 0.0, 1.0
            c = min(R - d, .35 * R) * .92
            t = m[i] + m[j]
            wi, wj = m[j] / t, m[i] / t
            x[i, 0] += a / d * c * wi
            x[i, 1] += b / d * c * wi
            x[j, 0] -= a / d * c * wj
            x[j, 1] -= b / d * c * wj
        for i in range(n):
            for k in range(len(seg)):
                ax, ay = seg[k, 0] + sv[k, 0] * (s + 1) * h, seg[k, 1] + sv[k, 1] * (s + 1) * h
                ux, uy = seg[k, 2] + sv[k, 2] * (s + 1) * h - ax, seg[k, 3] + sv[k, 3] * (s + 1) * h - ay
                R = r[i] + seg[k, 4]
                if min(ax, ax + ux) - R > x[i, 0] or max(ax, ax + ux) + R < x[i, 0] or min(ay, ay + uy) - R > x[i, 1] or max(ay, ay + uy) + R < x[i, 1]:
                    continue
                t = min(1.0, max(0.0, ((x[i, 0] - ax) * ux + (x[i, 1] - ay) * uy) / (ux * ux + uy * uy + 1e-9)))
                a, b = x[i, 0] - ax - t * ux, x[i, 1] - ay - t * uy
                d = math.sqrt(a * a + b * b)
                if d >= R:
                    continue
                if not solid:
                    hs[i] = max(hs[i], 300.0)
                    continue
                if d < 1e-6:
                    a, b, d = 0.0, -1.0, 1.0
                a, b = a / d, b / d
                wx, wy = sv[k, 0] * (1 - t) + sv[k, 2] * t, sv[k, 1] * (1 - t) + sv[k, 3] * t
                vn = -((pre[i, 0] - wx) * a + (pre[i, 1] - wy) * b)
                hs[i] = max(hs[i], vn, 1.0)
                c = min(R - d, .6 * r[i])
                x[i, 0] += a * c
                x[i, 1] += b * c
                if vn > 60:                                  # bounce off the moving machine
                    q[i, 0] -= a * (1 + 0.0) * h * (ew * vn + a * wx + b * wy) * .75
                    q[i, 1] -= b * (1 + 0.0) * h * (ew * vn + a * wx + b * wy) * .75
            d, a, b = _sd(wall, x[i, 0], x[i, 1])
            if d < r[i]:
                wx, wy = -turn * x[i, 1], turn * x[i, 0]
                vn = -(pre[i, 0] * a + pre[i, 1] * b)
                x[i, 0] += a * (r[i] - d)
                x[i, 1] += b * (r[i] - d)
                hw[i] = max(hw[i], vn)
                if vn > 60:
                    q[i, 0] = x[i, 0] - (pre[i, 0] + (1 + ew) * vn * a) * h
                    q[i, 1] = x[i, 1] - (pre[i, 1] + (1 + ew) * vn * b) * h
        for i in range(n):
            v[i, 0] = (x[i, 0] - q[i, 0]) / h
            v[i, 1] = (x[i, 1] - q[i, 1]) / h
        for k in range(np_):                                 # bounce between balls
            i, j = buf[k, 0], buf[k, 1]
            a, b = x[i, 0] - x[j, 0], x[i, 1] - x[j, 1]
            d = math.sqrt(a * a + b * b) + 1e-9
            a, b = a / d, b / d
            vn = -((pre[i, 0] - pre[j, 0]) * a + (pre[i, 1] - pre[j, 1]) * b)
            if vn > 90:
                now = (v[i, 0] - v[j, 0]) * a + (v[i, 1] - v[j, 1]) * b
                e = eb * vn - now
                if e > 0:
                    t = m[i] + m[j]
                    v[i, 0] += a * e * m[j] / t
                    v[i, 1] += b * e * m[j] / t
                    v[j, 0] -= a * e * m[i] / t
                    v[j, 1] -= b * e * m[i] / t
                hb[i], hb[j] = max(hb[i], vn), max(hb[j], vn)
    return 0


class Swarm:
    def __init__(self, arena, cap):
        self.a, self.cap, self.n = arena, cap, 0
        self.x, self.v, self.r, self.m = np.zeros((cap, 2)), np.zeros((cap, 2)), np.zeros(cap), np.ones(cap)
        self.g, self.pull, self.drag, self.turn, self.ew, self.eb = np.array([0.0, 700.0]), 0.0, 0.02, 0.0, .93, .5
        self.hs, self.hw, self.hb = np.zeros(cap), np.zeros(cap), np.zeros(cap)
        self.head, self.nxt, self.cell = np.zeros(400000, np.int64), np.zeros(cap, np.int64), np.zeros(cap, np.int64)
        self.buf = np.zeros((cap * 6 + 100, 2), np.int64)
        self.seg, self.sv, self.solid = np.zeros((0, 5)), np.zeros((0, 4)), True

    def add(self, x, v, r, m=None):
        x = np.atleast_2d(np.asarray(x, float))
        k = min(len(x), self.cap - self.n)
        i = np.arange(self.n, self.n + k)
        self.x[i], self.r[i] = x[:k], r
        self.v[i] = np.broadcast_to(np.asarray(v, float), x.shape)[:k]
        self.m[i] = m if m is not None else 1.0
        self.n += k
        return i

    def keep(self, mask):
        k = np.nonzero(mask[:self.n])[0]
        for q in (self.x, self.v, self.r, self.m):
            q[:len(k)] = q[k]
        self.n = len(k)

    def machine(self, now, soon, solid):
        """segments (x1, y1, x2, y2, half thickness) at the start and at the end of this picture"""
        self.seg, self.solid = np.asarray(now, float).reshape(-1, 5), solid
        self.sv = (np.asarray(soon, float).reshape(-1, 5)[:, :4] - self.seg[:, :4]) * FPS

    def step(self):
        n = self.n
        if n:
            _step(self.x, self.v, self.r, self.m, n, self.g, self.pull, self.drag, self.a.map, self.turn, self.seg, self.sv, self.solid, self.ew, self.eb, 1 / FPS,
                  self.head, self.nxt, self.cell, self.buf, self.hs, self.hw, self.hb)
            if not np.isfinite(self.x[:n]).all():
                raise FloatingPointError("the simulation became unstable")


# ---------------------------------------------------------------- arenas
def _ngon(n, R, a0=0.0):
    a = a0 + np.arange(n) * 2 * math.pi / n
    return np.stack([np.cos(a), np.sin(a)], 1) * R


def _round(p, k):
    """polygon with soft corners"""
    p = np.asarray(p, float)
    out = []
    for i in range(len(p)):
        a, b, c = p[i - 1], p[i], p[(i + 1) % len(p)]
        u, w = b + (a - b) / np.linalg.norm(a - b) * k, b + (c - b) / np.linalg.norm(c - b) * k
        t = np.linspace(0, 1, 12)[:, None]
        out.append((1 - t) ** 2 * u + 2 * t * (1 - t) * b + t ** 2 * w)
    return np.concatenate(out)


def _heart():
    t = np.linspace(0, 2 * math.pi, 240, endpoint=False)
    p = np.stack([16 * np.sin(t) ** 3, -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))], 1)
    return (p - (0, 2.2)) * 32.5


def _egg():
    t = np.linspace(0, 2 * math.pi, 200, endpoint=False)
    return np.stack([405 * np.sin(t) * (1 + .13 * -np.cos(t) * -1), -470 * np.cos(t)], 1)


SHAPES = {
    "circle": lambda: _ngon(240, 470),
    "wide": lambda: _round([(-600, -400), (600, -400), (600, 400), (-600, 400)], 26),
    "square": lambda: _round([(-450, -450), (450, -450), (450, 450), (-450, 450)], 60),
    "hexagon": lambda: _round(_ngon(6, 520, 0) * (1, 1), 30),
    "octagon": lambda: _ngon(8, 490, math.pi / 8),
    "capsule": lambda: np.concatenate([_ngon(120, 340, -math.pi / 2)[:61] + (250, 0), _ngon(120, 340, math.pi / 2)[:61] - (250, 0)]),
    "heart": _heart,
    "egg": _egg,
    "shield": lambda: _round([(-430, -440), (430, -440), (430, 60), (0, 470), (-430, 60)], 90),
    "house": lambda: _round([(-440, 460), (-440, -110), (0, -480), (440, -110), (440, 460)], 30),
    "diamond": lambda: _round([(0, -490), (600, 0), (0, 490), (-600, 0)], 60),
    "cup": lambda: _round([(-520, -430), (520, -430), (360, 440), (-360, 440)], 50),
}


class Arena:
    cache = {}

    def __new__(cls, shape):
        if shape not in cls.cache:
            cls.cache[shape] = super().__new__(cls)
        return cls.cache[shape]

    def __reduce__(self):
        return Arena, (self.shape,)

    def __init__(self, shape):
        if hasattr(self, "map"):
            return
        self.shape, self.pts = shape, np.asarray(SHAPES[shape](), float)
        threads = cv2.getNumThreads()                        # one thread and four threads blur a tiny bit differently: enough for another winner
        cv2.setNumThreads(1)
        big = np.zeros((4 * GY, 4 * GX), np.uint8)           # two dots a unit
        cv2.fillPoly(big, [np.round((self.pts + (GX, GY)) * 32).astype(np.int32)], 255, cv2.LINE_8, 4)
        d = cv2.distanceTransform(big, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) - cv2.distanceTransform(255 - big, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        self.map = cv2.GaussianBlur(d, (0, 0), 1.0)[::2, ::2].astype(np.float64) / 2
        cv2.setNumThreads(threads)
        self.area = float((big > 0).sum()) / 4
        j, i = np.unravel_index(np.argmax(self.map), self.map.shape)
        self.R = float(self.map.max())                       # largest circle that fits, and its middle
        self.mid = np.array([i - GX, j - GY], float) if self.R - self.map[GY, GX] > 6 else np.zeros(2)
        self.x0, self.y0 = self.pts.min(0)
        self.x1, self.y1 = self.pts.max(0)

    def inside(self, x, r=0.0):
        x = np.atleast_2d(x)
        i, j = np.clip(np.rint(x[:, 0] + GX).astype(int), 0, 2 * GX - 1), np.clip(np.rint(x[:, 1] + GY).astype(int), 0, 2 * GY - 1)
        return self.map[j, i] >= r

    def width(self, y):
        """how far left and right the arena reaches at height y"""
        k = np.nonzero(self.map[int(np.clip(round(y + GY), 0, 2 * GY - 1))] > 0)[0]
        return (k[0] - GX, k[-1] - GX) if len(k) else (0, 0)
