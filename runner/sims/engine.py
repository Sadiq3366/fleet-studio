"""Small 2D physics engine for the satisfying simulations (numpy + scipy, no game engine needed).

World units are pixels of the 16:9 layout; the arena is centred on (0, 0) with radius ARENA (y points down).
Balls are arrays (fast for thousands); walls are circles, convex polygons and capsule segments that may rotate or move.
Every step returns the wall hits, so a scene can play a note, split a ball, grow a wall ...
"""
import math

import numpy as np
from scipy.spatial import cKDTree

ARENA = 400.0


class Balls:
    def __init__(self):
        self.x = np.zeros((0, 2))
        self.v = np.zeros((0, 2))
        self.r = np.zeros(0)
        self.col = np.zeros((0, 3), np.uint8)
        self.tag = np.zeros(0, np.int32)        # team / id / generation - free for the scene
        self.cool = np.zeros(0)                 # seconds until this ball may trigger a rule again

    def __len__(self):
        return len(self.r)

    def add(self, x, v, r, col, tag=0):
        x = np.atleast_2d(np.asarray(x, float))
        n = len(x)
        v = np.broadcast_to(np.asarray(v, float), (n, 2))
        r = np.broadcast_to(np.asarray(r, float), (n,))
        col = np.broadcast_to(np.asarray(col, np.uint8), (n, 3))
        tag = np.broadcast_to(np.asarray(tag, np.int32), (n,))
        self.x = np.vstack([self.x, x])
        self.v = np.vstack([self.v, v])
        self.r = np.concatenate([self.r, r])
        self.col = np.vstack([self.col, col])
        self.tag = np.concatenate([self.tag, tag])
        self.cool = np.concatenate([self.cool, np.zeros(n)])
        return np.arange(len(self.r) - n, len(self.r))

    def keep(self, mask):
        self.x, self.v, self.r = self.x[mask], self.v[mask], self.r[mask]
        self.col, self.tag, self.cool = self.col[mask], self.tag[mask], self.cool[mask]


class Hit:
    """Balls that touched one wall during a step: indices, impact speed, contact points."""
    __slots__ = ("wall", "idx", "speed", "point")

    def __init__(self, wall, idx, speed, point):
        self.wall, self.idx, self.speed, self.point = wall, idx, speed, point


def _reflect(b, idx, n, depth, wall_v, e, min_speed):
    """push balls idx out along normal n (pointing into the free side) and bounce their velocity."""
    b.x[idx] += n * depth[:, None]
    rel = b.v[idx] - wall_v
    vn = np.einsum("ij,ij->i", rel, n)
    into = vn < 0
    imp = -vn * into
    b.v[idx] = wall_v + rel + ((1 + e) * imp)[:, None] * n
    if min_speed:
        sp = np.linalg.norm(b.v[idx], axis=1)
        low = into & (sp < min_speed) & (sp > 1e-6)
        if low.any():
            k = idx[low]
            b.v[k] *= (min_speed / sp[low])[:, None]
    return into, imp


class CircleWall:
    """Ring wall. inside=True keeps balls in; gaps = [(angle, half_width)] rotate with the wall."""

    def __init__(self, c=(0, 0), R=ARENA, inside=True, gaps=(), omega=0.0, angle=0.0, e=1.0, width=6.0):
        self.c = np.array(c, float)
        self.R, self.inside, self.gaps = float(R), inside, list(gaps)
        self.omega, self.angle, self.e, self.width = omega, angle, e, width
        self.alive = True

    def update(self, dt):
        self.angle += self.omega * dt

    def in_gap(self, ang):
        if not self.gaps:
            return np.zeros(len(ang), bool)
        m = np.zeros(len(ang), bool)
        for g, hw in self.gaps:
            d = (ang - (g + self.angle) + math.pi) % (2 * math.pi) - math.pi
            m |= np.abs(d) < hw
        return m

    def collide(self, b, min_speed=0.0):
        if not len(b) or not self.alive:
            return None
        d = b.x - self.c
        dist = np.hypot(d[:, 0], d[:, 1]) + 1e-9
        if self.inside and not self.gaps:          # solid ring: also catches fast balls that went through it
            cand = np.nonzero(dist + b.r > self.R)[0]
        elif self.inside:                          # ring with a door: balls already outside are free
            cand = np.nonzero((dist + b.r > self.R) & (dist < self.R + np.maximum(b.r, 10.0)))[0]
        else:
            cand = np.nonzero(dist < self.R + b.r)[0]
        if not len(cand):
            return None
        ang = np.arctan2(d[cand, 1], d[cand, 0])
        cand = cand[~self.in_gap(ang)]
        if not len(cand):
            return None
        u = d[cand] / dist[cand, None]
        if self.inside:
            n, depth = -u, dist[cand] + b.r[cand] - self.R
        else:
            n, depth = u, self.R + b.r[cand] - dist[cand]
        p = self.c + u * self.R
        wv = self.omega * np.stack([-(p[:, 1] - self.c[1]), p[:, 0] - self.c[0]], 1)
        into, imp = _reflect(b, cand, n, depth, wv, self.e, min_speed)
        return Hit(self, cand[into], imp[into], p[into])


class PolyWall:
    """Convex polygon that keeps balls inside. skip = edge indices that are open (balls escape there)."""

    def __init__(self, c=(0, 0), R=ARENA, sides=6, angle=0.0, omega=0.0, e=1.0, skip=(), width=6.0, gap=1.0):
        self.gap = gap                       # open part of a skipped edge (1 = whole edge open, 0.2 = small door)
        self.c = np.array(c, float)
        self.R, self.sides, self.angle, self.omega, self.e = float(R), int(sides), angle, omega, e
        self.skip, self.width, self.alive = set(skip), width, True

    def update(self, dt):
        self.angle += self.omega * dt

    def verts(self):
        a = self.angle + np.arange(self.sides) * 2 * math.pi / self.sides - math.pi / 2
        return self.c + self.R * np.stack([np.cos(a), np.sin(a)], 1)

    def collide(self, b, min_speed=0.0):
        if not len(b) or not self.alive:
            return None
        P = self.verts()
        Q = np.roll(P, -1, 0)
        E = Q - P
        L = np.hypot(E[:, 0], E[:, 1])
        T = E / L[:, None]
        N = np.stack([-T[:, 1], T[:, 0]], 1)          # inward for counter-clockwise order in y-down space
        if np.dot(self.c - P[0], N[0]) < 0:
            N = -N
        rel = b.x[:, None, :] - P[None]                       # (n, e, 2)
        s = np.einsum("neb,eb->ne", rel, N)                   # distance inside per edge
        along = np.einsum("neb,eb->ne", rel, T)
        # only balls whose centre is inside the polygon (escaped balls are free)
        ns = np.delete(s, sorted(self.skip), 1) if self.skip else s
        inside = (ns > -0.5 * b.r[:, None]).all(1)
        best_idx, best_n, best_depth, best_p = [], [], [], []
        for k in range(self.sides):
            if k in self.skip and self.gap >= 1:
                continue
            cond = inside & (s[:, k] < b.r) & (along[:, k] > -b.r * 0.5) & (along[:, k] < L[k] + b.r * 0.5)
            if k in self.skip:                 # door in the middle of this edge
                g0, g1 = L[k] * (1 - self.gap) / 2, L[k] * (1 + self.gap) / 2
                cond &= (along[:, k] < g0) | (along[:, k] > g1)
            m = np.nonzero(cond)[0]
            if not len(m):
                continue
            best_idx.append(m)
            best_n.append(np.broadcast_to(N[k], (len(m), 2)))
            best_depth.append(b.r[m] - s[m, k])
            best_p.append(P[k] + T[k] * np.clip(along[m, k], 0, L[k])[:, None])
        if not best_idx:
            return None
        idx = np.concatenate(best_idx)
        n = np.concatenate(best_n)
        depth = np.concatenate(best_depth)
        p = np.concatenate(best_p)
        wv = self.omega * np.stack([-(p[:, 1] - self.c[1]), p[:, 0] - self.c[0]], 1)
        into, imp = _reflect(b, idx, n, depth, wv, self.e, min_speed)
        return Hit(self, idx[into], imp[into], p[into])


class Segment:
    """Thick line (capsule). Can move (vel) or spin around pivot (omega). Two-sided."""

    def __init__(self, a, b, thick=6.0, e=0.6, vel=(0, 0), omega=0.0, pivot=None, kind="wall", col=None):
        self.a, self.b = np.array(a, float), np.array(b, float)
        self.thick, self.e, self.vel = thick, e, np.array(vel, float)
        self.omega = omega
        self.pivot = np.array(pivot, float) if pivot is not None else (self.a + self.b) / 2
        self.kind, self.col, self.alive = kind, col, True

    def update(self, dt):
        if self.omega:
            c, s = math.cos(self.omega * dt), math.sin(self.omega * dt)
            Rm = np.array([[c, -s], [s, c]])
            self.a = self.pivot + Rm @ (self.a - self.pivot)
            self.b = self.pivot + Rm @ (self.b - self.pivot)
        if self.vel.any():
            self.a += self.vel * dt
            self.b += self.vel * dt
            self.pivot += self.vel * dt

    def collide(self, b, min_speed=0.0):
        if not len(b) or not self.alive:
            return None
        ab = self.b - self.a
        L2 = float(ab @ ab) + 1e-9
        t = np.clip(((b.x - self.a) @ ab) / L2, 0, 1)
        p = self.a + t[:, None] * ab
        d = b.x - p
        dist = np.hypot(d[:, 0], d[:, 1]) + 1e-9
        m = np.nonzero(dist < b.r + self.thick / 2)[0]
        if not len(m):
            return None
        n = d[m] / dist[m, None]
        depth = b.r[m] + self.thick / 2 - dist[m]
        wv = self.vel + self.omega * np.stack([-(p[m, 1] - self.pivot[1]), p[m, 0] - self.pivot[0]], 1)
        into, imp = _reflect(b, m, n, depth, wv, self.e, min_speed)
        return Hit(self, m, imp, p[m])


class Box:
    """Axis aligned brick (for brick breaker). hp counts down on each hit."""

    def __init__(self, x0, y0, x1, y1, hp=1, col=(255, 255, 255)):
        self.x0, self.y0, self.x1, self.y1, self.hp, self.col, self.alive = x0, y0, x1, y1, hp, col, True


def collide_boxes(b, boxes, e=1.0):
    """balls vs bricks; returns list of (box, ball index). Few balls, many boxes -> loop balls, vector boxes."""
    live = [k for k in boxes if k.alive]
    if not live or not len(b):
        return []
    B = np.array([[k.x0, k.y0, k.x1, k.y1] for k in live])
    out = []
    for i in range(len(b)):
        cx = np.clip(b.x[i, 0], B[:, 0], B[:, 2])
        cy = np.clip(b.x[i, 1], B[:, 1], B[:, 3])
        dx, dy = b.x[i, 0] - cx, b.x[i, 1] - cy
        d2 = dx * dx + dy * dy
        hit = np.nonzero(d2 < b.r[i] ** 2)[0]
        if not len(hit):
            continue
        j = hit[np.argmin(d2[hit])]
        d = math.sqrt(d2[j])
        if d < 1e-6:                                   # centre inside the brick: push out the short way
            n = np.array([0.0, -1.0 if b.v[i, 1] > 0 else 1.0])
            depth = b.r[i]
        else:
            n = np.array([dx[j], dy[j]]) / d
            depth = b.r[i] - d
        b.x[i] += n * depth
        vn = b.v[i] @ n
        if vn < 0:
            b.v[i] -= (1 + e) * vn * n
        out.append((live[j], i))
    return out


class World:
    def __init__(self, gravity=(0, 900), collide=False, e_ball=0.85, iters=2, drag=0.0):
        self.b = Balls()
        self.g = np.array(gravity, float)
        self.walls = []
        self.collide, self.e_ball, self.iters, self.drag = collide, e_ball, iters, drag
        self.min_speed = 0.0
        self.pairs = np.zeros((0, 2), int)

    def step(self, dt):
        b = self.b
        for w in self.walls:
            w.update(dt)
        if len(b):
            b.v += self.g * dt
            if self.drag:
                b.v *= 1 - self.drag * dt
            b.x += b.v * dt
            b.cool -= dt
        self.pairs = np.zeros((0, 2), int)
        hits = []
        for it in range(self.iters if self.collide else 1):
            if self.collide and len(b) > 1:
                self._balls(first=it == 0)
            for w in self.walls:
                h = w.collide(b, self.min_speed)
                if h is not None and it == 0 and len(h.idx):
                    hits.append(h)
        return hits

    def _balls(self, first):
        b = self.b
        rmax = float(b.r.max())
        tree = cKDTree(b.x)
        pr = tree.query_pairs(2 * rmax, output_type="ndarray")
        if not len(pr):
            return
        i, j = pr[:, 0], pr[:, 1]
        d = b.x[j] - b.x[i]
        dist = np.hypot(d[:, 0], d[:, 1]) + 1e-9
        rs = b.r[i] + b.r[j]
        m = dist < rs
        if not m.any():
            return
        i, j, d, dist, rs = i[m], j[m], d[m], dist[m], rs[m]
        if first:
            self.pairs = np.stack([i, j], 1)
        n = d / dist[:, None]
        mi, mj = b.r[i] ** 2, b.r[j] ** 2
        wi, wj = mj / (mi + mj), mi / (mi + mj)
        over = (rs - dist) * 0.8
        corr_i = -n * (over * wi)[:, None]
        corr_j = n * (over * wj)[:, None]
        np.add.at(b.x, i, corr_i)
        np.add.at(b.x, j, corr_j)
        vrel = np.einsum("ij,ij->i", b.v[j] - b.v[i], n)
        app = vrel < 0
        if app.any():
            J = -(1 + self.e_ball) * vrel[app] / (1 / mi[app] + 1 / mj[app])
            np.add.at(b.v, i[app], -n[app] * (J / mi[app])[:, None])
            np.add.at(b.v, j[app], n[app] * (J / mj[app])[:, None])


class Fx:
    """Debris / sparks with no collisions: explosions, shattered rings, crumbs."""

    def __init__(self, gravity=600.0):
        self.x = np.zeros((0, 2))
        self.v = np.zeros((0, 2))
        self.life = np.zeros(0)
        self.max = np.zeros(0)
        self.r = np.zeros(0)
        self.col = np.zeros((0, 3), np.uint8)
        self.g = gravity

    def burst(self, p, col, n=24, speed=380, r=3.0, life=0.9, rng=None, spread=None):
        rng = rng or np.random.default_rng()
        p = np.atleast_2d(np.asarray(p, float))
        if len(p) == 1:
            p = np.repeat(p, n, 0) + rng.normal(0, spread or 1, (n, 2))
        n = len(p)
        a = rng.uniform(0, 2 * math.pi, n)
        s = rng.uniform(0.25, 1, n) * speed
        self.x = np.vstack([self.x, p])
        self.v = np.vstack([self.v, np.stack([np.cos(a) * s, np.sin(a) * s - speed * 0.25], 1)])
        lf = rng.uniform(0.5, 1, n) * life
        self.life = np.concatenate([self.life, lf])
        self.max = np.concatenate([self.max, lf])
        self.r = np.concatenate([self.r, rng.uniform(0.5, 1, n) * r])
        self.col = np.vstack([self.col, np.broadcast_to(np.asarray(col, np.uint8), (n, 3))])

    def step(self, dt):
        if not len(self.life):
            return
        self.v[:, 1] += self.g * dt
        self.x += self.v * dt
        self.life -= dt
        k = self.life > 0
        if not k.all():
            self.x, self.v, self.life, self.max = self.x[k], self.v[k], self.life[k], self.max[k]
            self.r, self.col = self.r[k], self.col[k]
