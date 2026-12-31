"""3D physics for the "lab" style: soft and rigid bodies, balls and brush hair against moving solid shapes (numba).

Position based dynamics with small steps. Units: metre, second; z is up. Everything in the picture is what this file
computed: Blender only draws the saved positions.
  prims   solid shapes (box, cylinder, sphere, capsule, ring, funnel, cone, plate with a hole), fixed or moving
  bodies  lattices of small spheres; softness 0 = rigid (shape matching), 1..100 = springs that get weaker
  balls   single loose spheres
  hair    strands on a body that bend, touch the shapes and push the body back
"""
import math

import numpy as np
from numba import njit, prange

BOX, CYL, SPHERE, CAPSULE, RING, FUNNEL, CONE, HOLED = range(8)
KINDS = dict(box=BOX, cyl=CYL, sphere=SPHERE, capsule=CAPSULE, ring=RING, funnel=FUNNEL, cone=CONE, holed=HOLED)
G = 9.81
MANY = 1000000                                               # body numbers of the small boxes of add_many()


@njit(cache=True, fastmath=True)
def sdf(k, a, x, y, z):
    """signed distance in the shape's own frame. a = 5 sizes (see prim())."""
    if k == BOX or k == HOLED:                              # half sizes, rounding, [hole radius]
        r = a[3]
        qx, qy, qz = abs(x) - a[0] + r, abs(y) - a[1] + r, abs(z) - a[2] + r
        d = math.sqrt(max(qx, 0) ** 2 + max(qy, 0) ** 2 + max(qz, 0) ** 2) + min(max(qx, max(qy, qz)), 0.0) - r
        if k == HOLED:
            d = max(d, a[4] - math.sqrt(x * x + y * y))
        return d
    if k == CYL:                                            # radius, half height, rounding
        r = a[2]
        q, h = math.sqrt(x * x + y * y) - a[0] + r, abs(z) - a[1] + r
        return math.sqrt(max(q, 0) ** 2 + max(h, 0) ** 2) + min(max(q, h), 0.0) - r
    if k == SPHERE:
        return math.sqrt(x * x + y * y + z * z) - a[0]
    if k == CAPSULE:                                        # radius, half length of the straight part
        zz = z - min(max(z, -a[1]), a[1])
        return math.sqrt(x * x + y * y + zz * zz) - a[0]
    if k == RING:                                           # big radius, tube radius
        q = math.sqrt(x * x + y * y) - a[0]
        return math.sqrt(q * q + z * z) - a[1]
    q = math.sqrt(x * x + y * y)                            # a slanted wall from (r0,-h) to (r1,+h)
    dx, dz = a[1] - a[0], 2 * a[2]
    L2 = dx * dx + dz * dz
    if k == FUNNEL:                                         # bottom radius, top radius, half height, wall thickness
        t = min(max(((q - a[0]) * dx + (z + a[2]) * dz) / L2, 0.0), 1.0)
        return math.sqrt((q - a[0] - t * dx) ** 2 + (z + a[2] - t * dz) ** 2) - a[3]
    side = ((q - a[0]) * dz - (z + a[2]) * dx) / math.sqrt(L2)      # solid cone: bottom radius, top radius, half height
    return max(side, abs(z) - a[2])


@njit(cache=True, fastmath=True)
def _touch(k, a, P, R, bound, x, y, z, r, out):
    """depth of a sphere in a shape (positive = overlaps), out = normal in the world"""
    dx, dy, dz = x - P[0], y - P[1], z - P[2]
    if dx * dx + dy * dy + dz * dz > (bound + r) ** 2:
        return -1.0
    lx = R[0, 0] * dx + R[1, 0] * dy + R[2, 0] * dz
    ly = R[0, 1] * dx + R[1, 1] * dy + R[2, 1] * dz
    lz = R[0, 2] * dx + R[1, 2] * dy + R[2, 2] * dz
    d = sdf(k, a, lx, ly, lz)
    if d >= r:
        return -1.0
    e = 1e-4
    nx = sdf(k, a, lx + e, ly, lz) - sdf(k, a, lx - e, ly, lz)
    ny = sdf(k, a, lx, ly + e, lz) - sdf(k, a, lx, ly - e, lz)
    nz = sdf(k, a, lx, ly, lz + e) - sdf(k, a, lx, ly, lz - e)
    s = math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-12
    nx, ny, nz = nx / s, ny / s, nz / s
    out[0] = R[0, 0] * nx + R[0, 1] * ny + R[0, 2] * nz
    out[1] = R[1, 0] * nx + R[1, 1] * ny + R[1, 2] * nz
    out[2] = R[2, 0] * nx + R[2, 1] * ny + R[2, 2] * nz
    return r - d


@njit(cache=True, fastmath=True, parallel=True)
def _solids(p, x, v, r, w, hitv, hitk, dt, PK, PA, PP, PR, PV, PW, PB, PF, bounce, vfix):
    """push spheres out of the shapes, with friction against the moving surface"""
    n = len(p)
    for i in prange(n):
        if w[i] == 0:
            continue
        nn = np.empty(3)
        for k in range(len(PK)):
            c = _touch(PK[k], PA[k], PP[k], PR[k], PB[k], p[i, 0], p[i, 1], p[i, 2], r[i], nn)
            if c <= 0:
                continue
            rx, ry, rz = p[i, 0] - PP[k, 0], p[i, 1] - PP[k, 1], p[i, 2] - PP[k, 2]
            sx = PV[k, 0] + PW[k, 1] * rz - PW[k, 2] * ry
            sy = PV[k, 1] + PW[k, 2] * rx - PW[k, 0] * rz
            sz = PV[k, 2] + PW[k, 0] * ry - PW[k, 1] * rx
            vn = (v[i, 0] - sx) * nn[0] + (v[i, 1] - sy) * nn[1] + (v[i, 2] - sz) * nn[2]
            if -vn > hitv[i]:
                hitv[i] = -vn
                hitk[i] = k
            for d in range(3):
                p[i, d] += nn[d] * c
            if vn < -0.4 and bounce[i] > 0:                 # a bounce: extra speed away, applied after the step
                for d in range(3):
                    vfix[i, d] += -bounce[i] * vn * nn[d]
            tx = p[i, 0] - x[i, 0] - sx * dt
            ty = p[i, 1] - x[i, 1] - sy * dt
            tz = p[i, 2] - x[i, 2] - sz * dt
            q = tx * nn[0] + ty * nn[1] + tz * nn[2]
            tx, ty, tz = tx - q * nn[0], ty - q * nn[1], tz - q * nn[2]
            t = math.sqrt(tx * tx + ty * ty + tz * tz) + 1e-12
            f = min(1.0, PF[k] * c / t)
            p[i, 0] -= f * tx
            p[i, 1] -= f * ty
            p[i, 2] -= f * tz


@njit(cache=True, fastmath=True)
def _springs(p, w, A, B, L, C, dt):
    q = 1.0 / (dt * dt)
    for e in range(len(A)):
        i, j = A[e], B[e]
        dx, dy, dz = p[i, 0] - p[j, 0], p[i, 1] - p[j, 1], p[i, 2] - p[j, 2]
        d = math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-12
        s = (L[e] - d) / (d * (w[i] + w[j] + C[e] * q + 1e-12))
        if d < .74 * L[e] and w[i] + w[j] > 0:               # jelly can be pressed, but not to nothing: it keeps its volume
            s = max(s, .5 * (.74 * L[e] - d) / (d * (w[i] + w[j])))
        for k, dd in ((0, dx), (1, dy), (2, dz)):
            p[i, k] += w[i] * s * dd
            p[j, k] -= w[j] * s * dd


@njit(cache=True, fastmath=True)
def _match(p, rest, q, a, b, stiff):
    """pull particles a..b to the best rigid copy of their rest shape. q = the body's quaternion (kept between steps)"""
    c = np.zeros(3)
    for i in range(a, b):
        c += p[i]
    c /= b - a
    M = np.zeros((3, 3))
    for i in range(a, b):
        for u in range(3):
            for t in range(3):
                M[u, t] += (p[i, u] - c[u]) * rest[i, t]
    R = np.empty((3, 3))
    for _ in range(12):                                     # Mueller 2016: robust rotation part of a matrix
        w0, x0, y0, z0 = q
        R[0, 0], R[0, 1], R[0, 2] = 1 - 2 * (y0 * y0 + z0 * z0), 2 * (x0 * y0 - w0 * z0), 2 * (x0 * z0 + w0 * y0)
        R[1, 0], R[1, 1], R[1, 2] = 2 * (x0 * y0 + w0 * z0), 1 - 2 * (x0 * x0 + z0 * z0), 2 * (y0 * z0 - w0 * x0)
        R[2, 0], R[2, 1], R[2, 2] = 2 * (x0 * z0 - w0 * y0), 2 * (y0 * z0 + w0 * x0), 1 - 2 * (x0 * x0 + y0 * y0)
        ox = oy = oz = 0.0
        den = 1e-9
        for t in range(3):
            ox += R[1, t] * M[2, t] - R[2, t] * M[1, t]
            oy += R[2, t] * M[0, t] - R[0, t] * M[2, t]
            oz += R[0, t] * M[1, t] - R[1, t] * M[0, t]
            den += R[0, t] * M[0, t] + R[1, t] * M[1, t] + R[2, t] * M[2, t]
        ox, oy, oz = ox / abs(den), oy / abs(den), oz / abs(den)
        an = math.sqrt(ox * ox + oy * oy + oz * oz)
        if an < 1e-9:
            break
        s, co = math.sin(an / 2) / an, math.cos(an / 2)
        a1, b1, c1, d1 = co, ox * s, oy * s, oz * s
        q[0] = a1 * w0 - b1 * x0 - c1 * y0 - d1 * z0
        q[1] = a1 * x0 + b1 * w0 + c1 * z0 - d1 * y0
        q[2] = a1 * y0 - b1 * z0 + c1 * w0 + d1 * x0
        q[3] = a1 * z0 + b1 * y0 - c1 * x0 + d1 * w0
        q /= math.sqrt((q * q).sum())
    for i in range(a, b):
        for u in range(3):
            g = c[u] + R[u, 0] * rest[i, 0] + R[u, 1] * rest[i, 1] + R[u, 2] * rest[i, 2]
            p[i, u] += stiff * (g - p[i, u])


@njit(cache=True, fastmath=True, parallel=True)
def _many(p, x, v, fix, rest, Q, a, n, m, dt):
    """n small rigid bodies of m spheres each, one after the other from sphere a on"""
    for k in prange(n):
        i, j = a + k * m, a + (k + 1) * m
        _match(p, rest, Q[k], i, j, 1.0)
        f = np.zeros(3)
        for q in range(i, j):
            for d in range(3):
                f[d] += fix[q, d] / m
        for q in range(i, j):
            for d in range(3):
                v[q, d] = (p[q, d] - x[q, d]) / dt * (1 - .1 * dt) + f[d]


@njit(cache=True, fastmath=True)
def _pairs(p, r, body, rest, margin, out):
    """neighbour list: spheres of different bodies, or of one soft body that are far apart in its rest shape"""
    n = len(p)
    if n < 2:
        return 0
    h = 2 * r.max() + margin
    lo = np.array([p[:, 0].min(), p[:, 1].min(), p[:, 2].min()])
    H = 1
    while H < 2 * n:
        H *= 2
    head = np.full(H, -1, np.int64)
    nxt = np.empty(n, np.int64)
    cell = np.empty((n, 3), np.int64)
    m = 0
    for i in range(n):
        for d in range(3):
            cell[i, d] = int((p[i, d] - lo[d]) / h)
        cx, cy, cz = cell[i]
        for ax in range(cx - 1, cx + 2):
            for ay in range(cy - 1, cy + 2):
                for az in range(cz - 1, cz + 2):
                    j = head[((ax * 73856093) ^ (ay * 19349663) ^ (az * 83492791)) & (H - 1)]
                    while j >= 0:
                        if cell[j, 0] == ax and cell[j, 1] == ay and cell[j, 2] == az:
                            s = r[i] + r[j]
                            d2 = (p[i, 0] - p[j, 0]) ** 2 + (p[i, 1] - p[j, 1]) ** 2 + (p[i, 2] - p[j, 2]) ** 2
                            ok = d2 < (s + margin) ** 2
                            if ok and body[i] >= 0 and body[i] == body[j]:
                                q2 = ((rest[i] - rest[j]) ** 2).sum()
                                ok = q2 > (1.6 * s) ** 2
                            if ok and m < len(out):
                                out[m, 0], out[m, 1] = i, j
                                m += 1
                        j = nxt[j]
        k = ((cx * 73856093) ^ (cy * 19349663) ^ (cz * 83492791)) & (H - 1)
        nxt[i] = head[k]
        head[k] = i
    return m


@njit(cache=True, fastmath=True)
def _contacts(p, x, v, r, w, pairs, m, mu, hitv, hitk):
    for e in range(m):
        i, j = pairs[e]
        s = r[i] + r[j]
        dx, dy, dz = p[i, 0] - p[j, 0], p[i, 1] - p[j, 1], p[i, 2] - p[j, 2]
        d2 = dx * dx + dy * dy + dz * dz
        if d2 >= s * s or w[i] + w[j] == 0:
            continue
        d = math.sqrt(d2) + 1e-12
        dx, dy, dz = dx / d, dy / d, dz / d
        vn = (v[i, 0] - v[j, 0]) * dx + (v[i, 1] - v[j, 1]) * dy + (v[i, 2] - v[j, 2]) * dz
        if -vn > hitv[i]:
            hitv[i] = -vn
            hitk[i] = -2
        c = (s - d)
        tx = (p[i, 0] - x[i, 0]) - (p[j, 0] - x[j, 0])
        ty = (p[i, 1] - x[i, 1]) - (p[j, 1] - x[j, 1])
        tz = (p[i, 2] - x[i, 2]) - (p[j, 2] - x[j, 2])
        q = tx * dx + ty * dy + tz * dz
        tx, ty, tz = tx - q * dx, ty - q * dy, tz - q * dz
        f = min(1.0, mu * c / (math.sqrt(tx * tx + ty * ty + tz * tz) + 1e-12))
        a, b = w[i] / (w[i] + w[j]), w[j] / (w[i] + w[j])
        for k, nk, tk in ((0, dx, tx), (1, dy, ty), (2, dz, tz)):
            p[i, k] += a * (c * nk - f * tk)
            p[j, k] -= b * (c * nk - f * tk)


@njit(cache=True, fastmath=True, parallel=True)
def skin(p, rest, near, wt, inv, cr, off, flat, out):
    """points that ride on a lattice: each follows the local stretch and turn of its 24 nearest particles"""
    for i in prange(len(near)):
        c = np.zeros(3)
        for k in range(near.shape[1]):
            for d in range(3):
                c[d] += wt[i, k] * p[near[i, k], d]
        A = np.zeros((3, 3))
        for k in range(near.shape[1]):
            j = near[i, k]
            for a in range(3):
                for b in range(3):
                    A[a, b] += wt[i, k] * (p[j, a] - c[a]) * (rest[j, b] - cr[i, b])
        F = np.zeros((3, 3))
        for a in range(3):
            for b in range(3):
                F[a, b] = A[a, 0] * inv[i, 0, b] + A[a, 1] * inv[i, 1, b] + A[a, 2] * inv[i, 2, b]
        if flat:                                            # a sheet is one layer of spheres: its thickness follows the surface
            nx = F[1, 0] * F[2, 1] - F[2, 0] * F[1, 1]
            ny = F[2, 0] * F[0, 1] - F[0, 0] * F[2, 1]
            nz = F[0, 0] * F[1, 1] - F[1, 0] * F[0, 1]
            s = math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-9
            F[0, 2], F[1, 2], F[2, 2] = nx / s, ny / s, nz / s
        for a in range(3):
            out[i, a] = c[a] + F[a, 0] * off[i, 0] + F[a, 1] * off[i, 1] + F[a, 2] * off[i, 2]


@njit(cache=True, fastmath=True, parallel=True)
def _hair(h, hv, root, tip, seg, stiff, dt, G, PK, PA, PP, PR, PB, push):
    """one step of all strands. root/tip = where the strand grows from and to. push = how much each is bent away"""
    n, m = h.shape[0], h.shape[1]
    for i in prange(n):
        nn = np.empty(3)
        dx, dy, dz = tip[i, 0] - root[i, 0], tip[i, 1] - root[i, 1], tip[i, 2] - root[i, 2]
        s = math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-12
        dx, dy, dz = dx / s, dy / s, dz / s
        push[i] = 0.0
        for d in range(3):
            h[i, 0, d] = root[i, d]
        for k in range(1, m):
            ox, oy, oz = h[i, k]
            x = ox + hv[i, k, 0] * dt
            y = oy + hv[i, k, 1] * dt
            z = oz + hv[i, k, 2] * dt - G * dt * dt
            gx, gy, gz = h[i, k - 1, 0] + dx * seg, h[i, k - 1, 1] + dy * seg, h[i, k - 1, 2] + dz * seg
            x += stiff * (gx - x)
            y += stiff * (gy - y)
            z += stiff * (gz - z)
            for j in range(len(PK)):
                c = _touch(PK[j], PA[j], PP[j], PR[j], PB[j], x, y, z, 0.006, nn)
                if c > 0:
                    x, y, z = x + nn[0] * c, y + nn[1] * c, z + nn[2] * c
                    push[i] += 1.0
                    for d in range(3):                      # the bend it causes is what pushes the body back
                        push_d = nn[d]
                        hv[i, 0, d] += push_d
            ax, ay, az = x - h[i, k - 1, 0], y - h[i, k - 1, 1], z - h[i, k - 1, 2]
            q = seg / (math.sqrt(ax * ax + ay * ay + az * az) + 1e-12)
            x, y, z = h[i, k - 1, 0] + ax * q, h[i, k - 1, 1] + ay * q, h[i, k - 1, 2] + az * q
            hv[i, k, 0], hv[i, k, 1], hv[i, k, 2] = (x - ox) / dt * .995, (y - oy) / dt * .995, (z - oz) / dt * .995
            h[i, k, 0], h[i, k, 1], h[i, k, 2] = x, y, z


def euler(rx=0.0, ry=0.0, rz=0.0):
    """rotation matrix from degrees (x, then y, then z)"""
    a, b, c = np.radians([rx, ry, rz])
    X = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    Y = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    Z = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return Z @ Y @ X


def prim(kind, size, pos, rot=(0, 0, 0), mat="granite", mu=0.35, move=None, look=None):
    """a solid shape. size: box (hx,hy,hz,round) cyl (r,hh,round) sphere (r) capsule (r,hh) ring (R,r)
    funnel (r_bottom,r_top,hh,wall) cone (r_bottom,r_top,hh) holed (hx,hy,hz,round,hole)
    move(t) -> (pos, rot in degrees). look = extra facts for the picture."""
    return dict(kind=kind, size=[float(s) for s in size], pos=tuple(map(float, pos)), rot=tuple(map(float, rot)), mat=mat,
                mu=mu, move=move, look=look or {})


def _bound(q):
    s = q["size"]
    return {"box": lambda: math.hypot(*s[:3]), "holed": lambda: math.hypot(*s[:3]), "cyl": lambda: math.hypot(s[0], s[1]),
            "sphere": lambda: s[0], "capsule": lambda: s[0] + s[1], "ring": lambda: s[0] + s[1],
            "funnel": lambda: math.hypot(max(s[0], s[1]), s[2]) + s[3],
            "cone": lambda: math.hypot(max(s[0], s[1]), s[2])}[q["kind"]]()


def spring(softness, sp):
    """softness 1..100 % -> how much a spring gives (compliance). Even steps on the label = even factors in stiffness."""
    return 1.0 / (90000.0 * 10 ** (-3.0 * softness / 100.0))


def keep(softness):
    """how strongly a soft body goes back to its own shape (1/s2). Without it very soft bodies fold up like paper"""
    return 10 ** (4 - 2.3 * softness / 100) if softness > 0 else 0.0


class World:
    def __init__(self, prims, fps=30, sub=20, mu=0.25):
        self.prims, self.fps, self.sub, self.mu = prims, fps, sub, mu
        self.K = np.array([KINDS[q["kind"]] for q in prims], np.int64)
        self.A = np.zeros((len(prims), 5))
        for i, q in enumerate(prims):
            self.A[i, :len(q["size"])] = q["size"]
        self.B = np.array([_bound(q) for q in prims]) + 1e-3
        self.F = np.array([q["mu"] for q in prims], float)
        self.x, self.r, self.w = np.zeros((0, 3)), np.zeros(0), np.zeros(0)
        self.body, self.rest, self.bounce = np.zeros(0, np.int64), np.zeros((0, 3)), np.zeros(0)
        self.bodies, self.skins, self.hair = [], [], None
        self.ea, self.eb, self.el, self.ec = [], [], [], []
        self.balls, self.g, self.force, self.many = None, G, None, None

    def _add(self, pts, r, body, w, bounce):
        a = len(self.x)
        pts = np.asarray(pts, float)
        n = len(pts)
        self.x = np.vstack([self.x, pts])
        self.r = np.concatenate([self.r, np.full(n, float(r))])
        self.w = np.concatenate([self.w, np.full(n, float(w))])
        self.body = np.concatenate([self.body, np.full(n, body, np.int64)])
        self.bounce = np.concatenate([self.bounce, np.full(n, float(bounce))])
        self.rest = np.vstack([self.rest, pts - pts.mean(0)])
        return a, a + n

    def add_balls(self, pts, r, weight=1.0, bounce=0.35):
        a, b = self._add(pts, r, -1, 1.0 / weight, bounce)
        self.balls = (a, b)

    def add_many(self, half, places, rots=None, weight=1.0, bounce=.1, mats=("gold",), fine=1):
        """hundreds or thousands of small boxes (half = half sizes). places n x 3, rots n x 3 degrees"""
        import lab_shapes as S
        half, places = np.asarray(half, float), np.asarray(places, float)
        r = float(half.min()) * .52
        ax = []
        for h in half:
            k = max(2, int(round((h - r) / r * fine)) + 1)
            ax.append(np.linspace(-(h - r), h - r, k) if h > half.min() * 1.05 else np.array([-(h - r), h - r]))
        T = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
        n, m = len(places), len(T)
        R = np.array([euler(*q) for q in rots]) if rots is not None else np.tile(np.eye(3), (n, 1, 1))
        a, _ = self._add((np.einsum("nab,mb->nma", R, T) + places[:, None]).reshape(-1, 3), r, 0, m / (weight * 400.0), bounce)
        self.rest[a:] = np.tile(T, (n, 1))
        self.body[a:] = MANY + np.repeat(np.arange(n), m)
        from scipy.spatial.transform import Rotation
        b = S.block(*half, min(.02, half.min() * .22), 2)
        self.many = dict(a=a, n=n, m=m, q=np.roll(Rotation.from_matrix(R).as_quat(), 1, axis=1).copy(), v=b["v"], f=b["f"], mats=list(mats))

    def add_body(self, inside, size, sp, softness, verts, normals, pos, rot=(0, 0, 0), weight=1.0, bounce=0.2, mat="red", hold=None):
        """inside(points, d) -> bool: the shape at the origin, made smaller by d. size = half box around it.
        verts/normals = the smooth surface to draw."""
        r = sp * 0.62
        ax = [np.arange(-math.floor((s - r) / sp + 1e-9), math.floor((s - r) / sp + 1e-9) + 1) * sp for s in size]
        P = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
        P = P[inside(P, r)]
        R = euler(*rot)
        a, b = self._add(P @ R.T + np.asarray(pos, float), r, len(self.bodies), len(P) / (weight * 400.0), bounce)
        self.rest[a:b] = P - P.mean(0)
        from scipy.spatial import cKDTree
        T = cKDTree(P)
        if softness > 0:
            e = T.query_pairs(sp * 1.75, output_type="ndarray")
            e = e[np.random.default_rng(1).permutation(len(e))]
            self.ea.append(e[:, 0] + a)
            self.eb.append(e[:, 1] + a)
            self.el.append(np.linalg.norm(P[e[:, 0]] - P[e[:, 1]], axis=1))
            self.ec.append(np.full(len(e), spring(softness, sp) * self.w[a]))
        q = np.array([1.0, 0, 0, 0])
        if any(rot):
            from scipy.spatial.transform import Rotation
            q = np.roll(Rotation.from_matrix(R).as_quat(), 1)
        self.bodies.append(dict(a=a, b=b, q=q, soft=float(softness), mat=mat, sp=sp, keep=keep(softness) if hold is None else hold))
        self.skins.append(dict(self._skin(np.asarray(verts, float), P, a, sp), mat=mat))
        return len(self.bodies) - 1

    def _skin(self, V, P, a, sp):
        from scipy.spatial import cKDTree
        k = min(24, len(P))
        d, j = cKDTree(P).query(V, k=k)
        w = np.exp(-(d / (1.35 * sp)) ** 2 + (d[:, :1] / (1.35 * sp)) ** 2) * np.clip(1.02 - (d / d[:, -1:]) ** 4, .001, 1)
        w /= w.sum(1, keepdims=True)
        c = (w[..., None] * P[j]).sum(1)
        q = P[j] - c[:, None]
        M = np.einsum("nk,nka,nkb->nab", w, q, q) + np.eye(3) * (0.05 * sp) ** 2
        mean = P.mean(0)
        return dict(near=j + a, w=w, inv=np.linalg.inv(M), c=c - mean, off=V - c, flat=bool(np.ptp(P[:, 2]) < 1e-6))

    def add_shards(self, shape, sp, pieces, pos, rot=(0, 0, 0), weight=1.0, breaks=2.2, mat="red", seed=3, centre=None):
        """a hard, brittle body: one solid piece until something hits it faster than `breaks` m/s, then `pieces` sharp
        pieces that move on their own. centre = where the cracks are finest (in the shape's frame).
        Two skins: the smooth body before the break, the pieces after it. -> (body, faces of the pieces)"""
        from scipy.spatial import ConvexHull, HalfspaceIntersection, cKDTree
        rng = np.random.default_rng(seed)
        b = self.add_body(shape["inside"], shape["size"], sp, 0, shape["v"], shape["n"], pos, rot, weight, .1, mat)
        B = self.bodies[b]
        a, z = B["a"], B["b"]
        P = self.rest[a:z]
        mean = (self.x[a:z] - np.asarray(pos, float)).mean(0) @ euler(*rot)
        want = P[rng.choice(len(P), min(pieces, len(P) // 5), replace=False, p=None)]
        if centre is not None:                               # small pieces near the hit, big ones far away
            d = np.linalg.norm(P - (np.asarray(centre) - mean), axis=1)
            q = np.exp(-d / (.5 * max(shape["size"]))) + .08
            want = P[rng.choice(len(P), len(want), replace=False, p=q / q.sum())]
        S = want + rng.normal(0, .2 * sp, want.shape)
        while True:                                          # every piece needs a few spheres that are not in one plane
            own = cKDTree(S).query(P)[1]
            bad = [i for i in range(len(S)) if (own == i).sum() < 4 or np.linalg.svd(P[own == i] - P[own == i].mean(0), compute_uv=False)[2] < .3 * sp]
            if not bad:
                break
            S = np.delete(S, bad[0], 0)
        k = np.linspace(0, len(shape["v"]) - 1, min(len(shape["v"]), 1500 if shape.get("local") else 420)).astype(int)
        N, V = shape["n"][k], shape["v"][k] - mean
        shell = np.hstack([N, -(N * V).sum(1, keepdims=True)])
        verts, faces, own_v, n = [], [], [], 0
        for i in range(len(S)):
            o = np.delete(S, i, 0)
            m = o - S[i]
            L = np.linalg.norm(m, axis=1, keepdims=True)
            near = shell
            if shape.get("local"):                           # a ring is not convex: only the skin close to this piece counts
                k = np.nonzero(np.linalg.norm(V - S[i], axis=1) < shape["local"])[0]
                own_c = P[own == i].mean(0)
                near = shell[k][(N[k] @ own_c + shell[k, 3]) < -.15 * sp]
            H = np.vstack([near, np.hstack([m / L, -((m / L) * (o + S[i]) / 2).sum(1, keepdims=True)])])
            inner = S[i]
            if (H[:, :3] @ S[i] + H[:, 3]).max() > -1e-3:    # the point that is deepest inside
                from scipy.optimize import linprog
                q = linprog([0, 0, 0, -1], A_ub=np.hstack([H[:, :3], np.ones((len(H), 1))]), b_ub=-H[:, 3], bounds=[(-3, 3)] * 3 + [(None, None)])
                inner = q.x[:3]
            X = HalfspaceIntersection(H, inner).intersections
            X = X[np.unique(np.round(X, 5), axis=0, return_index=True)[1]]
            hull = ConvexHull(X)
            for t, e in zip(hull.simplices, hull.equations):  # own corners for every face: sharp, flat sides
                T = X[t]
                if np.cross(T[1] - T[0], T[2] - T[0]) @ e[:3] < 0:
                    T = T[::-1]
                verts.append(T)
                faces.append((n, n + 1, n + 2))
                own_v += [i] * 3
                n += 3
        self.skins[-1]["whole"] = b
        self.skins.append(dict(shards=b, v=np.vstack(verts), own=np.array(own_v), mat=mat))
        B.update(broken=False, breaks=breaks, own=own, count=len(S), t=None)
        return b, faces

    def _break(self, B):
        """the solid body becomes its pieces, each with the speed it had"""
        a, z = B["a"], B["b"]
        self.r[a:z] *= .5 / .62                              # pieces must not overlap, or they would explode
        P, base = self.rest[a:z].copy(), len(self.bodies)
        order = np.argsort(B["own"], kind="stable")
        inv = np.arange(z - a)[order]
        for x in ("x", "v", "r", "w", "bounce", "rest"):
            getattr(self, x)[a:z] = getattr(self, x)[a:z][inv]
        P, own = P[inv], B["own"][inv]
        B["parts"], B["means"] = [], np.array([P[own == i].mean(0) for i in range(B["count"])])
        for i in range(B["count"]):
            j = np.nonzero(own == i)[0]
            u, v = a + j[0], a + j[-1] + 1
            self.rest[u:v] = P[j] - B["means"][i]
            self.body[u:v] = base + i
            self.bodies.append(dict(a=u, b=v, q=B["q"].copy(), soft=0.0, mat=B["mat"], sp=B["sp"], piece=True))
            B["parts"].append(base + i)
        B["broken"], B["b"] = True, B["a"]                   # the whole body is over: an empty range
        return inv

    def _pieces(self, s):
        B = self.bodies[s["shards"]]
        if not B["broken"]:
            return np.full((len(s["v"]), 3), (0, 0, -3.9))
        out = np.empty((len(s["v"]), 3))
        for i, k in enumerate(B["parts"]):
            q = self.bodies[k]
            w, x, y, z = q["q"]
            R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                          [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
            m = s["own"] == i
            out[m] = (s["v"][m] - B["means"][i]) @ R.T + self.x[q["a"]:q["b"]].mean(0)
        return out

    def skinned(self, s):
        if "shards" in s:
            return self._pieces(s)
        if "whole" in s and self.bodies[s["whole"]]["broken"]:
            return np.full((len(s["near"]), 3), (0, 0, -3.9))
        out = np.empty((len(s["near"]), 3))
        skin(self.x, self.rest, s["near"], s["w"], s["inv"], s["c"], s["off"], s["flat"], out)
        return out

    def add_hair(self, body, roots, normals, length, points=6, stiff=0.12, back=0.0, damp=0.0):
        """strands from surface points of a body. back = how strongly a bent strand pushes the body,
        damp = how much of its speed the body loses in the brushes that touch something (1/s)"""
        b = self.bodies[body]
        P = self.rest[b["a"]:b["b"]]
        mean = 0.0
        a = self._skin(np.asarray(roots, float) + mean, P, b["a"], b["sp"])
        t = self._skin(np.asarray(roots, float) + 0.25 * b["sp"] * np.asarray(normals), P, b["a"], b["sp"])
        n = len(roots)
        r0, t0 = self.skinned(a), self.skinned(t)
        d = t0 - r0
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        seg = length / (points - 1)
        h = r0[:, None] + d[:, None] * (np.arange(points) * seg)[None, :, None]
        self.hair = dict(root=a, tip=t, h=h, v=np.zeros_like(h), seg=seg, stiff=stiff, back=back, damp=damp, push=np.zeros(n), body=body,
                         host=a["near"][:, 0])

    def pose(self, t):
        P = np.array([q["pos"] for q in self.prims], float)
        R = np.empty((len(P), 3, 3))
        for i, q in enumerate(self.prims):
            rot = q["rot"]
            if q["move"]:
                P[i], rot = q["move"](t)
            if rot[0] == "spin":                            # a lying cylinder that turns about its own axis
                R[i] = (euler(90, 0, 0) if rot[1] == "y" else euler(0, 90, 0)) @ euler(0, 0, -rot[2] if rot[1] == "y" else rot[2])
            else:
                R[i] = euler(*rot)
        return P, R

    def run(self, seconds, forces=None, watch=None):
        """-> dict of arrays per frame. forces(world, t) may change self.v (wind, magnets).
        watch(world, t) -> True ends the round half a second later."""
        n, fps = len(self.x), self.fps
        dt = 1.0 / fps / self.sub
        self.v = np.zeros((n, 3))
        ea = np.concatenate(self.ea) if self.ea else np.zeros(0, np.int64)
        eb = np.concatenate(self.eb) if self.eb else np.zeros(0, np.int64)
        el = np.concatenate(self.el) if self.el else np.zeros(0)
        ec = np.concatenate(self.ec) if self.ec else np.zeros(0)
        pairs = np.empty((max(2000, 40 * n), 2), np.int64)
        moving = [i for i, q in enumerate(self.prims) if q["move"]]
        frames, stop = int(round(seconds * fps)), None
        F = dict(manyp=[], manyq=[], balls=[], hair=[], pos=[], rot=[], rub=[], events=[], skins=[[] for _ in self.skins])
        last = np.full(n, -1.0)
        for f in range(frames):
            P0, R0 = self.pose(f / fps)
            if self.balls:
                F["balls"].append(self.x[self.balls[0]:self.balls[1]].astype(np.float32))
            if self.many:
                M = self.many
                F["manyp"].append(self.x[M["a"]:M["a"] + M["n"] * M["m"]].reshape(M["n"], M["m"], 3).mean(1).astype(np.float32))
                F["manyq"].append(M["q"].astype(np.float32).copy())
            for s, o in zip(self.skins, F["skins"]):
                o.append(self.skinned(s).astype(np.float32))
            if self.hair:
                F["hair"].append(self.hair["h"].astype(np.float32))
                F["rub"].append(float((self.hair["push"] > 0).mean()))
            F["pos"].append(P0)
            F["rot"].append(R0)
            if stop is not None and f >= stop:
                break
            m = 0
            for s in range(self.sub):
                t = f / fps + s * dt
                P, R = (self.pose(t + dt) if moving else (P0, R0))
                V, W = np.zeros_like(P), np.zeros_like(P)
                if moving:
                    Pb, Rb = self.pose(t)
                    V = (P - Pb) / dt
                    for i in moving:
                        S = (R[i] - Rb[i]) @ Rb[i].T / dt
                        W[i] = S[2, 1], S[0, 2], S[1, 0]
                self.v[self.w > 0, 2] -= self.g * dt
                if forces or self.force:
                    (forces or self.force)(self, t, dt)
                p = self.x + self.v * dt
                if s % 5 == 0:
                    top = float(np.sqrt((self.v ** 2).sum(1).max())) if n else 0
                    m = _pairs(p, self.r, self.body, self.rest, min(2 * top * dt * 5 + 1e-3, float(self.r.max())), pairs)
                if len(ea):
                    _springs(p, self.w, ea, eb, el, ec, dt)
                    for b in self.bodies:
                        if b["soft"] > 0 and b.get("keep"):
                            _match(p, self.rest, b["q"], b["a"], b["b"], 1 - math.exp(-b["keep"] * dt * dt))
                hv, hk, fix = np.zeros(n), np.full(n, -1, np.int64), np.zeros((n, 3))
                _contacts(p, self.x, self.v, self.r, self.w, pairs, m, self.mu, hv, hk)
                _solids(p, self.x, self.v, self.r, self.w, hv, hk, dt, self.K, self.A, P, R, V, W, self.B, self.F, self.bounce, fix)
                for b in list(self.bodies):
                    if b.get("breaks") and not b["broken"] and hv[b["a"]:b["b"]].max() > b["breaks"]:
                        a, z = b["a"], b["b"]
                        self.v[a:z] += .25 * (hv[a:z, None] > .5) * fix[a:z]
                        o = self._break(b)
                        b["t"], m = t, 0
                        for y in (p, hv, hk, fix):
                            y[a:z] = y[a:z][o]
                for b in self.bodies:
                    if b["soft"] <= 0 and b["b"] > b["a"]:
                        _match(p, self.rest, b["q"], b["a"], b["b"], 1.0)
                self.v = (p - self.x) / dt * (1 - 0.15 * dt) + fix
                for b in self.bodies:                       # inner friction: a jelly stops trembling
                    a, z = b["a"], b["b"]
                    if b["soft"] <= 0 and z > a:
                        self.v[a:z] = (p[a:z] - self.x[a:z]) / dt + fix[a:z].mean(0)
                if self.many:
                    M = self.many
                    _many(p, self.x, self.v, fix, self.rest, M["q"], M["a"], M["n"], M["m"], dt)
                self.x = p
                if self.ea:
                    _calm(self.v, ea, eb, min(1.0, 6.0 * dt))
                if self.hair:
                    H = self.hair
                    H["v"][:, 0] = 0
                    _hair(H["h"], H["v"], self.skinned(H["root"]), self.skinned(H["tip"]) + H.get("bend", 0.0), H["seg"], H["stiff"], dt, self.g,
                          self.K, self.A, P, R, self.B, H["push"])
                    if "lay" in H:                       # grass that was run over stays down
                        hit = H["push"] > 0
                        H["bend"][hit] += (H["lay"][hit] - H["bend"][hit]) * .10
                    if H["back"]:
                        b = self.bodies[H["body"]]
                        J = H["v"][:, 0] * (H["back"] * dt * 400.0 / 1.0)
                        np.add.at(self.v, H["host"], J * self.w[b["a"]])
                        if H["damp"]:
                            self.v[b["a"]:b["b"]] *= math.exp(-H["damp"] * dt * min(1.0, 5 * float((H["push"] > 0).mean())))
                loud = np.nonzero((hv > 0.5) & (t - last > 0.09))[0]
                for i in loud:
                    F["events"].append((t, *self.x[i], hv[i], hk[i], self.body[i] if self.body[i] < MANY else -1))
                    last[i] = t
            gone = self.x[:, 2] < -2.2                       # far below the picture: rest there
            for b in self.bodies:
                gone[b["a"]:b["b"]] = gone[b["a"]:b["b"]].all() if b["b"] > b["a"] else False
            self.v[gone], self.w[gone] = 0, 0
            if watch and stop is None and watch(self, (f + 1) / fps):
                stop = f + 1 + int(.5 * fps)
        for k in ("balls", "hair", "pos", "rot", "manyp", "manyq"):
            F[k] = np.array(F[k])
        F["skins"] = [np.array(s) for s in F["skins"]]
        F["events"] = np.array(F["events"], float).reshape(-1, 7)
        F["frames"] = len(F["pos"])
        return F

    def deepest(self):
        """worst overlap of a sphere centre with a solid shape: > 0 means something went through a wall"""
        P, R = self.pose(0)
        if any(q["move"] for q in self.prims):
            return 0.0
        o, d = np.empty(3), 0.0
        for i in range(len(self.x)):
            for k in range(len(P)):
                c = _touch(self.K[k], self.A[k], P[k], R[k], self.B[k], *self.x[i], self.r[i], o)
                d = max(d, c / self.r[i])
        return d


@njit(cache=True, fastmath=True)
def _calm(v, A, B, k):
    for e in range(len(A)):
        i, j = A[e], B[e]
        for d in range(3):
            q = 0.5 * k * (v[j, d] - v[i, d])
            v[i, d] += q
            v[j, d] -= q
