"""One solver for every material: water, grains, soft bodies, bricks, cloth and rope (extended position based dynamics).

World units: 100 units = 1 metre, y points down, the picture is 1 metre deep. Mass is in kg, so forces and litres are real values.
Water, grains and bodies touch each other; bonds carry force and break when the force or the stretch is too big.
"""
import math

import numpy as np
from numba import njit

M = 100.0                                        # world units in one metre
G = 9.81 * M
WATER, GRAIN, BODY = 0, 1, 2


@njit(cache=True)
def _pairs(x, n, rc, out):
    """all pairs closer than rc (cell grid) -> how many"""
    x0, y0 = 1e18, 1e18
    x1, y1 = -1e18, -1e18
    for i in range(n):
        x0, y0, x1, y1 = min(x0, x[i, 0]), min(y0, x[i, 1]), max(x1, x[i, 0]), max(y1, x[i, 1])
    nx, ny = int((x1 - x0) / rc) + 1, int((y1 - y0) / rc) + 1
    start = np.zeros(nx * ny + 1, np.int64)
    cell = np.empty(n, np.int64)
    for i in range(n):
        cell[i] = int((y1 - x[i, 1]) / rc) * nx + int((x[i, 0] - x0) / rc)
        start[cell[i] + 1] += 1
    for c in range(nx * ny):
        start[c + 1] += start[c]
    fill, order = start.copy(), np.empty(n, np.int64)
    for i in range(n):
        order[fill[cell[i]]] = i
        fill[cell[i]] += 1
    k, r2 = 0, rc * rc
    for c in range(nx * ny):                     # from the floor upwards: piles settle faster
        cx, cy = c % nx, c // nx
        for a in range(start[c], start[c + 1]):
            i = order[a]
            for dx, dy in ((0, 0), (1, 0), (-1, 1), (0, 1), (1, 1)):
                ex, ey = cx + dx, cy + dy
                if ex < 0 or ex >= nx or ey >= ny:
                    continue
                d = ey * nx + ex
                for b in range(a + 1 if d == c else start[d], start[d + 1]):
                    j = order[b]
                    if (x[i, 0] - x[j, 0]) ** 2 + (x[i, 1] - x[j, 1]) ** 2 < r2 and k < len(out):
                        out[k, 0], out[k, 1] = i, j
                        k += 1
    return k


@njit(cache=True)
def _step(x, v, r, w, kind, body, n, link, rest, soft, fmax, smax, alive, peak, seg, segv, mu, g, h, sub, iters, sp, visc, buf, ev, hitv, bodyr):
    """sub small steps of h seconds. Returns (events, broken bonds, deepest wall overlap)."""
    H = 2.2 * sp
    H2 = H * H
    rho0 = 0.0
    for a in range(-3, 4):                       # density of a calm square lattice
        for b in range(-3, 4):
            d2 = (a * a + b * b) * sp * sp
            if d2 < H2:
                rho0 += (1 - d2 / H2) ** 3
    q = x.copy()
    lam = np.zeros(n)
    dp = np.zeros((n, 2))
    rho = np.zeros(n)
    nb = np.zeros(n)
    fl = np.zeros(len(rest))
    ne = nbroke = 0
    deep = 0.0
    water = False
    rm = 0.0
    for i in range(n):
        water |= kind[i] == WATER
        rm = max(rm, r[i])
    rc = max(H if water else 0.0, 2 * rm)
    for s in range(sub):
        for i in range(n):
            q[i] = x[i]
            if w[i] > 0:
                v[i, 0] += g[0] * h
                v[i, 1] += g[1] * h
            x[i, 0] += v[i, 0] * h
            x[i, 1] += v[i, 1] * h
        m = _pairs(x, n, rc * 1.04, buf)
        fl[:] = 0
        for it in range(iters):
            if water:                            # keep the water at its density
                rho[:] = 0
                nb[:] = 0
                lam[:] = 0
                for k in range(m):
                    i, j = buf[k, 0], buf[k, 1]
                    if kind[i] != WATER and kind[j] != WATER:
                        continue
                    d2 = (x[i, 0] - x[j, 0]) ** 2 + (x[i, 1] - x[j, 1]) ** 2
                    if d2 < H2:
                        u = (1 - d2 / H2) ** 3
                        rho[i] += u
                        rho[j] += u
                        gr = 6 * (1 - d2 / H2) ** 2 * math.sqrt(d2) / H2
                        nb[i] += 2 * gr * gr
                        nb[j] += 2 * gr * gr
                for i in range(n):
                    if kind[i] == WATER:
                        c = (rho[i] + 1) / rho0 - 1
                        lam[i] = -c * rho0 / (nb[i] + 0.02 * rho0 * rho0 / H2) if c > 0 else 0.0
                dp[:] = 0
                for k in range(m):
                    i, j = buf[k, 0], buf[k, 1]
                    if kind[i] != WATER and kind[j] != WATER:
                        continue
                    a, b = x[i, 0] - x[j, 0], x[i, 1] - x[j, 1]
                    d2 = a * a + b * b
                    if d2 < H2:
                        f = -(lam[i] + lam[j]) * 6 * (1 - d2 / H2) ** 2 / H2
                        wi, wj = w[i], w[j]
                        t = wi + wj
                        if t <= 0:
                            continue
                        f *= 1.0 if kind[i] == kind[j] else 2.0
                        dp[i, 0] += f * a * wi / t
                        dp[i, 1] += f * b * wi / t
                        dp[j, 0] -= f * a * wj / t
                        dp[j, 1] -= f * b * wj / t
                lim = 0.25 * sp
                for i in range(n):
                    a = math.sqrt(dp[i, 0] ** 2 + dp[i, 1] ** 2)
                    k2 = lim / a if a > lim else 1.0
                    x[i, 0] += dp[i, 0] * k2
                    x[i, 1] += dp[i, 1] * k2
            for k in range(m):                   # solid contacts with friction
                i, j = buf[k, 0], buf[k, 1]
                if kind[i] == WATER and kind[j] == WATER:
                    continue
                R = r[i] + r[j]
                if body[i] == body[j] and body[i] >= 0:
                    R *= bodyr
                a, b = x[i, 0] - x[j, 0], x[i, 1] - x[j, 1]
                d2 = a * a + b * b
                t = w[i] + w[j]
                if d2 >= R * R or t <= 0 or d2 < 1e-12:
                    continue
                d = math.sqrt(d2)
                a, b, c = a / d, b / d, R - d
                vn = -((v[i, 0] - v[j, 0]) * a + (v[i, 1] - v[j, 1]) * b)
                if it == 0 and vn > hitv and ne < len(ev) and (body[i] != body[j] or body[i] < 0):
                    ev[ne, 0], ev[ne, 1], ev[ne, 2], ev[ne, 3], ev[ne, 4], ev[ne, 5] = s, (x[i, 0] + x[j, 0]) / 2, (x[i, 1] + x[j, 1]) / 2, vn, i, j
                    ne += 1
                x[i, 0] += a * c * w[i] / t
                x[i, 1] += b * c * w[i] / t
                x[j, 0] -= a * c * w[j] / t
                x[j, 1] -= b * c * w[j] / t
                if kind[i] == WATER or kind[j] == WATER:
                    continue
                f = min(mu[i], mu[j])
                e = ((x[i, 0] - q[i, 0]) - (x[j, 0] - q[j, 0])) * -b + ((x[i, 1] - q[i, 1]) - (x[j, 1] - q[j, 1])) * a
                e = max(-f * c, min(f * c, e)) if abs(e) > f * c else e
                x[i, 0] -= -b * e * w[i] / t
                x[i, 1] -= a * e * w[i] / t
                x[j, 0] += -b * e * w[j] / t
                x[j, 1] += a * e * w[j] / t
            for k in range(len(rest)):           # bonds
                if not alive[k]:
                    continue
                i, j = link[k, 0], link[k, 1]
                a, b = x[i, 0] - x[j, 0], x[i, 1] - x[j, 1]
                d = math.sqrt(a * a + b * b) + 1e-9
                t = w[i] + w[j]
                if t <= 0:
                    continue
                al = soft[k] / (h * h)
                dl = (-(d - rest[k]) - al * fl[k]) / (t + al)
                fl[k] += dl
                x[i, 0] += a / d * dl * w[i]
                x[i, 1] += b / d * dl * w[i]
                x[j, 0] -= a / d * dl * w[j]
                x[j, 1] -= b / d * dl * w[j]
            for i in range(n):                   # walls
                if w[i] <= 0:
                    continue
                for k in range(len(seg)):
                    ax, ay = seg[k, 0] + segv[k, 0] * (s + 1) * h, seg[k, 1] + segv[k, 1] * (s + 1) * h
                    ux, uy = seg[k, 2] + segv[k, 2] * (s + 1) * h - ax, seg[k, 3] + segv[k, 3] * (s + 1) * h - ay
                    l2 = ux * ux + uy * uy
                    t = ((x[i, 0] - ax) * ux + (x[i, 1] - ay) * uy) / l2
                    t = min(1.0, max(0.0, t))
                    a, b = x[i, 0] - ax - t * ux, x[i, 1] - ay - t * uy
                    d2 = a * a + b * b
                    R = r[i]
                    if d2 >= R * R:
                        continue
                    d = math.sqrt(d2)
                    if d < 1e-6:
                        a, b, d = -uy, ux, math.sqrt(l2)
                        c = R
                    else:
                        c = R - d
                    a, b = a / d, b / d
                    wx = (segv[k, 0] * (1 - t) + segv[k, 2] * t)
                    wy = (segv[k, 1] * (1 - t) + segv[k, 3] * t)
                    vn = -((v[i, 0] - wx) * a + (v[i, 1] - wy) * b)
                    if it == 0 and vn > hitv and ne < len(ev):
                        ev[ne, 0], ev[ne, 1], ev[ne, 2], ev[ne, 3], ev[ne, 4], ev[ne, 5] = s, x[i, 0] - a * R, x[i, 1] - b * R, vn, i, -1 - k
                        ne += 1
                    x[i, 0] += a * c
                    x[i, 1] += b * c
                    if kind[i] != WATER:
                        e = (x[i, 0] - q[i, 0] - wx * h) * -b + (x[i, 1] - q[i, 1] - wy * h) * a
                        f = mu[i] * c
                        if abs(e) > f:
                            e = f if e > 0 else -f
                        x[i, 0] -= -b * e
                        x[i, 1] -= a * e
        for k in range(len(rest)):
            if alive[k]:
                i, j = link[k, 0], link[k, 1]
                F = -fl[k] / (h * h) / M         # newton; positive = pulled apart
                peak[k] += (F - peak[k]) * 0.2   # what the bond feels over a few steps
                d = math.sqrt((x[i, 0] - x[j, 0]) ** 2 + (x[i, 1] - x[j, 1]) ** 2)
                if peak[k] > fmax[k] or d > smax[k] * rest[k]:
                    alive[k] = False
                    nbroke += 1
        for i in range(n):
            if w[i] > 0:
                v[i, 0] = (x[i, 0] - q[i, 0]) / h
                v[i, 1] = (x[i, 1] - q[i, 1]) / h
        if water:                                # a little inner friction of the water
            dp[:] = 0
            for k in range(m):
                i, j = buf[k, 0], buf[k, 1]
                if kind[i] == WATER and kind[j] == WATER:
                    d2 = (x[i, 0] - x[j, 0]) ** 2 + (x[i, 1] - x[j, 1]) ** 2
                    if d2 < H2:
                        u = visc * (1 - d2 / H2) ** 3 / rho0
                        a, b = (v[j, 0] - v[i, 0]) * u, (v[j, 1] - v[i, 1]) * u
                        dp[i, 0] += a
                        dp[i, 1] += b
                        dp[j, 0] -= a
                        dp[j, 1] -= b
            v += dp
    for i in range(n):
        for k in range(len(seg)):
            ux, uy = seg[k, 2] - seg[k, 0] + (segv[k, 2] - segv[k, 0]) * sub * h, seg[k, 3] - seg[k, 1] + (segv[k, 3] - segv[k, 1]) * sub * h
            ax, ay = seg[k, 0] + segv[k, 0] * sub * h, seg[k, 1] + segv[k, 1] * sub * h
            t = min(1.0, max(0.0, ((x[i, 0] - ax) * ux + (x[i, 1] - ay) * uy) / (ux * ux + uy * uy)))
            d = math.sqrt((x[i, 0] - ax - t * ux) ** 2 + (x[i, 1] - ay - t * uy) ** 2)
            deep = max(deep, r[i] - d)
    return ne, nbroke, deep


class Matter:
    def __init__(self, cap=4000, spacing=11.0, sub=8, iters=2, gravity=(0.0, G), visc=0.03, hit=60.0, bodyr=0.8):
        self.n, self.sp, self.sub, self.iters = 0, spacing, sub, iters
        self.g, self.visc, self.hit, self.bodyr = np.array(gravity, float), visc, hit, bodyr
        self.x, self.v = np.zeros((cap, 2)), np.zeros((cap, 2))
        self.r, self.w, self.mu = np.zeros(cap), np.zeros(cap), np.zeros(cap)
        self.kind, self.body = np.zeros(cap, np.int64), np.full(cap, -1)
        self.link, self.rest, self.soft = np.zeros((0, 2), np.int64), np.zeros(0), np.zeros(0)
        self.fmax, self.smax, self.alive, self.peak = np.zeros(0), np.zeros(0), np.zeros(0, bool), np.zeros(0)
        self.seg, self.segv = np.zeros((0, 4)), np.zeros((0, 4))
        self.buf, self.ev = np.zeros((cap * 24, 2), np.int64), np.zeros((4000, 6))
        self.bodies, self.deep, self.broken = 0, 0.0, 0

    def add(self, x, r, kind=GRAIN, mass=None, density=1000.0, mu=0.5, v=(0, 0), body=-1):
        """density in kg/m3 of the area a particle stands for -> its indices"""
        x = np.atleast_2d(np.asarray(x, float))
        i = np.arange(self.n, self.n + len(x))
        if self.n + len(x) > len(self.x):
            raise ValueError("too many particles")
        self.x[i], self.v[i], self.r[i], self.mu[i] = x, v, r, mu
        area = (self.sp / M) ** 2 if kind == WATER else (2 * np.asarray(r) / M) ** 2
        self.w[i] = 1 / (np.asarray(mass, float) if mass is not None else density * area)
        self.kind[i], self.body[i] = kind, body
        self.n += len(x)
        return i

    def bond(self, a, b, soft=0.0, force=np.inf, stretch=np.inf):
        """soft in m/N; the bond breaks above force (newton) or when it is stretched more than stretch times"""
        a, b = np.atleast_1d(a), np.atleast_1d(b)
        k = np.arange(len(self.rest), len(self.rest) + len(a))
        full = lambda q, o: np.concatenate([o, np.broadcast_to(np.asarray(q, float), len(a))])       # noqa: E731
        self.link = np.vstack([self.link, np.stack([a, b], 1)])
        self.rest = np.concatenate([self.rest, np.hypot(*(self.x[a] - self.x[b]).T)])
        self.soft, self.fmax, self.smax = full(soft, self.soft), full(force, self.fmax), full(stretch, self.smax)
        self.alive, self.peak = np.concatenate([self.alive, np.ones(len(a), bool)]), full(0, self.peak)
        return k

    def new_body(self):
        self.bodies += 1
        return self.bodies - 1

    def walls(self, pts, closed=False):
        """a line of solid wall -> its segment numbers"""
        p = np.asarray(pts, float)
        s = np.hstack([p[:-1], p[1:]])
        if closed:
            s = np.vstack([s, np.hstack([p[-1], p[0]])])
        k = np.arange(len(self.seg), len(self.seg) + len(s))
        self.seg, self.segv = np.vstack([self.seg, s]), np.vstack([self.segv, np.zeros_like(s)])
        return k

    def drop(self, keep):
        """keep only these particles (only for worlds without bonds)"""
        k = np.nonzero(keep[:self.n])[0]
        for a in (self.x, self.v, self.r, self.w, self.mu, self.kind, self.body):
            a[:len(k)] = a[k]
        self.n = len(k)

    def step(self, dt):
        """-> contacts of this frame: (time in the frame, x, y, speed, particle, other particle or -1 - wall)"""
        n = self.n
        if not n:
            return self.ev[:0]
        h = dt / self.sub
        ne, br, deep = _step(self.x[:n], self.v[:n], self.r[:n], self.w[:n], self.kind[:n], self.body[:n], n, self.link, self.rest, self.soft,
                             self.fmax, self.smax, self.alive, self.peak, self.seg, self.segv, self.mu[:n], self.g, h, self.sub, self.iters, self.sp,
                             self.visc, self.buf, self.ev, self.hit, self.bodyr)
        self.seg = self.seg + self.segv * dt
        self.deep, self.broken = deep, self.broken + br
        if not np.isfinite(self.x[:n]).all():
            raise FloatingPointError("the simulation became unstable")
        e = self.ev[:ne].copy()
        e[:, 0] *= h
        return e
