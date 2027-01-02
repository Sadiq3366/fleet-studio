"""Ray tracer for space: balls with real maps, rings, stars, black holes, glossy boxes, a mirror floor or the sea.
Planets are perfect balls, so every ray is solved exactly: no triangles, no Blender, sharp in every size, seconds per 4K picture.

A picture = dict(balls=[...], boxes=[...], cam=dict(pos, look, fov, [roll]), env=dict(...)); see ball(), box(), ENV."""
import math
import os

import cv2
import numpy as np
from numba import njit, prange

HERE = os.path.dirname(os.path.abspath(__file__))
TEX = os.path.join(HERE, "tex")
PLANET, STAR, HOLE, GLOW, METAL = 0, 1, 2, 3, 4
CUT = 6                                                      # a planet with a quarter taken out
NS, NB = 40, 14
LUT = (np.arange(256) / 255.0) ** 2.2
LUT = LUT.astype(np.float32)


class Maps:
    """all maps of a video in one long array, each with smaller copies (far away balls must not flicker)"""

    def __init__(self, names):
        self.id, parts, table, off = {}, [], [], 0
        for n in ["sky"] + [n for n in dict.fromkeys(names) if n and n != "sky"]:
            if n.endswith("ring"):
                p = cv2.imread(os.path.join(TEX, "saturn_ring.png"), cv2.IMREAD_UNCHANGED)
                im = p[:, :, [2, 1, 0]].copy()
                self.alpha = p[0, :, 3].astype(np.float32) / 255
                self.ringcol = LUT[im[0]]
                continue
            im = cv2.imread(os.path.join(TEX, n + ".jpg"))
            if im is None:
                raise RuntimeError(f"map {n} is missing")
            im, row = cv2.cvtColor(im, cv2.COLOR_BGR2RGB), []
            for _ in range(9):
                h, w = im.shape[:2]
                row.append((off, w, h))
                parts.append(im.reshape(-1))
                off += im.size
                if h > 8:
                    im = cv2.resize(im, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
            self.id[n] = len(table)
            table.append(row)
        if not hasattr(self, "alpha"):
            self.alpha, self.ringcol = np.zeros(4, np.float32), np.zeros((4, 3), np.float32)
        self.data, self.table = np.concatenate(parts), np.array(table, np.int64)


def turn(tilt=0.0, spin=0.0, lean=0.0):
    """rotation of a ball: spin around its own axis, then the axis leans (degrees)"""
    a, b, c = np.radians([spin, tilt, lean])
    Z = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    Y = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    X = np.array([[1, 0, 0], [0, math.cos(c), -math.sin(c)], [0, math.sin(c), math.cos(c)]])
    return X @ Y @ Z


def ball(pos, r, tex=None, kind=PLANET, rot=None, color=(1, 1, 1), power=1.0, air=None, air_power=0.0, ring=None, ring_tint=(1, 1, 1), ring_power=1.0, bump=0.0, alpha=1.0):
    q = np.zeros(NS)
    q[0:3], q[3], q[4] = pos, r, kind
    q[5] = -1
    q[6:15] = (np.eye(3) if rot is None else rot).reshape(-1)
    q[15:18], q[18] = color, power
    if air is not None:
        q[19:22], q[22] = air, air_power
    if ring:
        q[23], q[24] = ring[0] * r, ring[1] * r
        q[25:28], q[28] = ring_tint, ring_power
        q[31] = ring[2] if len(ring) > 2 else 0              # 0 = the map of Saturn's rings, 1 = thin dark rings
    q[29], q[30] = bump, alpha
    return q, tex


def box(lo, hi, color, edge=(0, 0, 0), gloss=.25):
    q = np.zeros(NB)
    q[0:3], q[3:6], q[6:9], q[9:12], q[12] = lo, hi, color, edge, gloss
    return q


ENV = dict(light=(-.45, -.75, .55), suncol=(1.0, .97, .92), sun=1.55, ambient=.012, floor=1, floorcol=(.05, .053, .062), mirror=.30, sky=1.0, stars=.8, glow=(0, 0, 0), fade=60.0,
           water=0, time=0.0, lanes=0, lane=1.0, lanecol=(0, 0, 0), start=-1e9, finish=1e9, turn=0.0, rough=0.0)


@njit(fastmath=True, cache=True)
def _tex(data, tab, k, u, v, lod):
    lod = min(8.0, max(0.0, lod))
    l0 = int(lod)
    f = lod - l0
    r = g = b = 0.0
    for q in range(2):
        w = 1 - f if q == 0 else f
        if w < .004:
            continue
        off, W, H = tab[k, min(8, l0 + q)]
        x, y = (u - math.floor(u)) * W - .5, min(max(v, 0.0), 1.0) * H - .5
        x0, y0 = math.floor(x), math.floor(y)
        fx, fy = x - x0, y - y0
        for j in range(2):
            yy = min(max(int(y0) + j, 0), H - 1)
            wy = fy if j else 1 - fy
            for i in range(2):
                p = off + (yy * W + (int(x0) + i) % W) * 3
                ww = w * wy * (fx if i else 1 - fx)
                r += ww * LUT[data[p]]
                g += ww * LUT[data[p + 1]]
                b += ww * LUT[data[p + 2]]
    return r, g, b


@njit(fastmath=True, cache=True)
def _h(a, b, c):
    n = (a * 374761393 + b * 668265263 + c * 1274126177) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFFFF) / 16777216.0


@njit(fastmath=True, cache=True)
def _noise(x, y, z):
    ix, iy, iz = int(math.floor(x)), int(math.floor(y)), int(math.floor(z))
    x, y, z = x - ix, y - iy, z - iz
    x, y, z = x * x * (3 - 2 * x), y * y * (3 - 2 * y), z * z * (3 - 2 * z)
    s = 0.0
    for k in range(2):
        for j in range(2):
            for i in range(2):
                s += _h(ix + i, iy + j, iz + k) * (x if i else 1 - x) * (y if j else 1 - y) * (z if k else 1 - z)
    return s


@njit(fastmath=True, cache=True)
def _sky(data, tab, E, x, y, z, px):
    """the real Milky Way, with crisp stars on top"""
    c, s = math.cos(E[20]), math.sin(E[20])
    a, b = c * x - s * y, s * x + c * y
    y2, z2 = .5 * b - .866 * z, .866 * b + .5 * z            # the band of the Milky Way crosses the picture
    r, g, bl = _tex(data, tab, 0, math.atan2(y2, a) / 6.2831853 + .5, math.acos(max(-1.0, min(1.0, z2))) / 3.14159265, 1.0)
    r, g, bl = r * E[10] * 1.6, g * E[10] * 1.6, bl * E[10] * 1.6
    if E[11] > 0:
        ax, ay, az = abs(a), abs(y2), abs(z2)                # a cube around us, one star per cell
        if ax >= ay and ax >= az:
            f, p, q = (0 if a > 0 else 1), y2 / ax, z2 / ax
        elif ay >= az:
            f, p, q = (2 if y2 > 0 else 3), a / ay, z2 / ay
        else:
            f, p, q = (4 if z2 > 0 else 5), a / az, y2 / az
        N = 90.0
        u, v = (p + 1) * N, (q + 1) * N
        iu, iv = int(u), int(v)
        w = max(px * N * 1.15, .016)
        for dj in range(-1, 2):
            for di in range(-1, 2):
                m = _h(iu + di, iv + dj, f * 7 + 1)
                if m > .16:
                    continue
                sx, sy = iu + di + _h(iu + di, iv + dj, f * 7 + 2), iv + dj + _h(iu + di, iv + dj, f * 7 + 3)
                e = _h(iu + di, iv + dj, f * 7 + 4)
                br = (.05 + 1.5 * e ** 9) * E[11] * min(1.0, (.075 / w) ** 1.0)
                d = ((u - sx) ** 2 + (v - sy) ** 2) / (w * w)
                if d < 9:
                    t, k = _h(iu + di, iv + dj, f * 7 + 5), br * math.exp(-d)
                    r += k * (1.0 if t > .3 else .7)
                    g += k * .88
                    bl += k * (1.0 if t < .7 else .7)
    if z < .5:                                               # a soft glow over the horizon
        k = math.exp(-max(z, 0.0) * 7.0)
        r, g, bl = r + k * E[12], g + k * E[13], bl + k * E[14]
    return r, g, bl


# ---- models: atoms, molecules, living things, buildings, rockets, galaxies. A model = small solid parts in clusters (fast to miss), or a shape that is marched, or light in space
NG, NP = 28, 16


@njit(fastmath=True, cache=True)
def _part(q, ox, oy, oz, dx, dy, dz):
    """ray with one part (own space of the model) -> distance (-1 = missed), normal"""
    k = q[0]
    ax, ay, az, ra = ox - q[1], oy - q[2], oz - q[3], q[4]
    if k == 0:                                               # ball
        b = ax * dx + ay * dy + az * dz
        h = b * b - (ax * ax + ay * ay + az * az - ra * ra)
        if h <= 0:
            return -1.0, 0.0, 0.0, 0.0
        t = -b - math.sqrt(h)
        return t, (ax + dx * t) / ra, (ay + dy * t) / ra, (az + dz * t) / ra
    if k == 3:                                               # box, from a to b
        t0, t1, n = -1e12, 1e12, 0
        for i, o, d, lo, hi in ((0, ox, dx, q[1], q[5]), (1, oy, dy, q[2], q[6]), (2, oz, dz, q[3], q[7])):
            if abs(d) < 1e-12:
                if o < lo or o > hi:
                    return -1.0, 0.0, 0.0, 0.0
                continue
            a, b = (lo - o) / d, (hi - o) / d
            if min(a, b) > t0:
                t0, n = min(a, b), i
            t1 = min(t1, max(a, b))
        if t1 <= t0 or t0 <= 0:
            return -1.0, 0.0, 0.0, 0.0
        return t0, (-1.0 if dx > 0 else 1.0) if n == 0 else 0.0, (-1.0 if dy > 0 else 1.0) if n == 1 else 0.0, (-1.0 if dz > 0 else 1.0) if n == 2 else 0.0
    bx, by, bz = q[5] - q[1], q[6] - q[2], q[7] - q[3]
    m0, m1, m2 = bx * bx + by * by + bz * bz, ax * bx + ay * by + az * bz, dx * bx + dy * by + dz * bz
    m3, m5 = dx * ax + dy * ay + dz * az, ax * ax + ay * ay + az * az
    if k == 1:                                               # stick with round ends
        a = m0 - m2 * m2
        b, c = m0 * m3 - m1 * m2, m0 * m5 - m1 * m1 - ra * ra * m0
        h = b * b - a * c
        if h < 0:
            return -1.0, 0.0, 0.0, 0.0
        t = (-b - math.sqrt(h)) / max(a, 1e-15)
        y = m1 + t * m2
        if not 0 < y < m0:
            e = 0.0 if y <= 0 else 1.0
            cx, cy, cz = ax - e * bx, ay - e * by, az - e * bz
            b = dx * cx + dy * cy + dz * cz
            h = b * b - (cx * cx + cy * cy + cz * cz - ra * ra)
            if h <= 0:
                return -1.0, 0.0, 0.0, 0.0
            t = -b - math.sqrt(h)
            return t, (cx + dx * t) / ra, (cy + dy * t) / ra, (cz + dz * t) / ra
        y /= m0
        return t, (ax + dx * t - bx * y) / ra, (ay + dy * t - by * y) / ra, (az + dz * t - bz * y) / ra
    rb = q[8]                                                # cone or cylinder with flat ends
    i0 = 1 / math.sqrt(m0)
    if m1 < 0:
        if abs(m2) > 1e-15:
            t = -m1 / m2
            x, y, z = ax + dx * t, ay + dy * t, az + dz * t
            if t > 0 and x * x + y * y + z * z < ra * ra:
                return t, -bx * i0, -by * i0, -bz * i0
    elif m1 > m0:
        if abs(m2) > 1e-15:
            t = (m0 - m1) / m2
            x, y, z = ax - bx + dx * t, ay - by + dy * t, az - bz + dz * t
            if t > 0 and x * x + y * y + z * z < rb * rb:
                return t, bx * i0, by * i0, bz * i0
    rr = ra - rb
    hy = m0 + rr * rr
    k2, k1, k0 = m0 * m0 - m2 * m2 * hy, m0 * m0 * m3 - m1 * m2 * hy + m0 * ra * rr * m2, m0 * m0 * m5 - m1 * m1 * hy + m0 * ra * (rr * m1 * 2 - m0 * ra)
    h = k1 * k1 - k2 * k0
    if h < 0 or abs(k2) < 1e-18:
        return -1.0, 0.0, 0.0, 0.0
    t = (-k1 - math.sqrt(h)) / k2
    y = m1 + t * m2
    if y < 0 or y > m0 or t <= 0:
        return -1.0, 0.0, 0.0, 0.0
    nx = m0 * (m0 * (ax + t * dx) + rr * bx * ra) - bx * hy * y
    ny = m0 * (m0 * (ay + t * dy) + rr * by * ra) - by * hy * y
    nz = m0 * (m0 * (az + t * dz) + rr * bz * ra) - bz * hy * y
    q0 = 1 / math.sqrt(nx * nx + ny * ny + nz * nz + 1e-300)
    return t, nx * q0, ny * q0, nz * q0


@njit(fastmath=True, cache=True)
def _fbm(x, y, z, n):
    s, a = 0.0, .5
    for _ in range(n):
        s += a * _noise(x, y, z)
        x, y, z, a = x * 2.03 + 7.1, y * 2.03 + 3.3, z * 2.03 + 5.7, a * .5
    return s


@njit(fastmath=True, cache=True)
def _sdf(k, x, y, z, seed):
    """shapes that are no balls: distance to the surface (a little too small = safe)"""
    if k == 1:                                               # red blood cell
        p = math.sqrt(x * x + y * y)
        if p > .999:
            return math.sqrt((p - .97) ** 2 + z * z) - .03
        w = p * p
        return (abs(z) - .5 * math.sqrt(1 - w) * (.207 + 2.003 * w - 1.123 * w * w)) * .45
    if k == 2:                                               # a rock in space
        d = math.sqrt(x * x * .62 + y * y * 1.25 + z * z * 1.25)
        return (d - .60 - .42 * (_fbm(x * 1.7 + seed, y * 1.7, z * 1.7, 5) - .48)) * .55
    if k == 3:                                               # comet with two parts, like a duck
        a = math.sqrt((x + .36) ** 2 * .8 + y * y * 1.1 + (z + .16) ** 2 * 1.5) - .50
        b = math.sqrt((x - .47) ** 2 + y * y * 1.1 + (z - .13) ** 2) - .37
        h = min(1.0, max(0.0, .5 + .5 * (b - a) / .26))
        return (b * (1 - h) + a * h - .26 * h * (1 - h) - .20 * (_fbm(x * 2.6 + seed, y * 2.6, z * 2.6, 5) - .48)) * .6
    if k == 5:                                               # a spinning top of loose stones, like Bennu and Ryugu
        p = math.sqrt(x * x + y * y)
        d = .34 * (p * .76 + math.sqrt(z * z + .035) * .84) + .66 * math.sqrt(p * p + z * z * 1.2)
        u, v = max(0.0, _noise(x * 6 + seed, y * 6, z * 6) - .60), max(0.0, _noise(x * 14, y * 14 + seed, z * 14) - .58)
        return (d - .80 - .12 * (_fbm(x * 2.0 + seed, y * 2.0, z * 2.0, 4) - .48) - .15 * u - .09 * v) * .55
    if k == 6:                                               # a long bent stone with craters, like Eros
        w = z - .22 * x * x + .08
        d = math.sqrt(x * x * .80 + y * y * 3.4 + w * w * 3.4)
        c = 0.0
        for i in range(5):
            a = i * 2.4 + seed
            u, v, q = .62 * math.cos(a), .42 * math.sin(a * 1.7), .44 * math.sin(a)
            r = .15 + .05 * math.sin(a * 3.1)
            e = math.sqrt((x - u) ** 2 + (y - v) ** 2 + (w - q) ** 2) / r
            if e < 1.5:
                c += .085 * math.exp(-2.6 * e * e) - .022 * math.exp(-22 * (e - 1.0) ** 2)
        return (d - .84 + c - .22 * (_fbm(x * 2.0 + seed, y * 2.0, z * 2.0, 5) - .48)) * .42
    if k == 7:                                               # nearly round, battered by impacts, like Pallas and Hygiea
        d = math.sqrt(x * x + y * y * 1.1 + z * z * 1.14)
        c = 0.0
        for i in range(16):
            a, h = i * 2.39996 + seed, 1 - (i + .5) / 8
            m = math.sqrt(max(0.0, 1 - h * h)) * .92
            r = .09 + .17 * abs(math.sin(a * 2.3)) ** 2
            e = math.sqrt((x - m * math.cos(a)) ** 2 + (y - m * math.sin(a)) ** 2 + (z - .88 * h) ** 2) / r
            if e < 1.6:
                c += r * (.30 * math.exp(-2.4 * e ** 4) - .08 * math.exp(-20 * (e - 1.08) ** 2))
        return (d - .90 + c - .10 * (_fbm(x * 2.4 + seed, y * 2.4, z * 2.4, 6) - .48)) * .6
    p = math.sqrt(x * x + y * y)                             # mountain
    a, n, q = 0.0, .5, 1.3
    for _ in range(6):
        a += n * (1 - abs(2 * _noise(x * q + 11 + seed, y * q + 4, 2.5) - 1)) ** 1.6
        n, q = n * .48, q * 2.07
    c, e = (x / p, y / p) if p > 1e-6 else (1.0, 0.0)
    h = max(0.0, 1 - p / (1.72 * (.52 + .48 * min(1.0, p * 1.2) * _noise(c * 1.9 + 5 + seed, e * 1.9 + 5, 1.5) + .48 * (1 - min(1.0, p * 1.2)) * .5 + .12)))      # ridges run out to all sides
    return (z + 1 - 2.0 * h ** 1.35 * (.50 + .50 * a) / .80) * .38


@njit(fastmath=True, cache=True)
def _light(k, x, y, z, time, seed, fp):
    """things made of light: -> r, g, b, how much they hide"""
    if k == 50:                                              # electron cloud of an atom
        d = math.sqrt(x * x + y * y + z * z)
        e = math.exp(-3.1 * d) * (1 - min(1.0, d)) ** .5 * (.75 + .5 * _noise(x * 5, y * 5, z * 5 + time * .8))
        shell = math.exp(-((d - .90) / .045) ** 2) * .55
        return 1.1 * e + .22 * shell, 2.1 * e + .62 * shell, 3.4 * e + 1.1 * shell, .25 * e + .30 * shell
    if k == 51:                                              # spiral galaxy, flat in z
        p = math.sqrt(x * x + y * y)
        if p > 1:
            return 0.0, 0.0, 0.0, 0.0
        h = .012 + .060 * math.exp(-(p / .17) ** 2)
        v = math.exp(-abs(z) / h)
        if v < .02:
            return 0.0, 0.0, 0.0, 0.0
        a = math.atan2(y, x) + 4.6 * math.log(p + .07) - time * .05
        arm = (.5 + .5 * math.cos(2 * a)) ** 2.2 * .8 + .35 * (.5 + .5 * math.cos(4 * a + 1.3)) ** 3
        n = _fbm(x * 9 + seed, y * 9, z * 30, 4)
        e = math.exp(-p * 3.3) * (1 - p) ** .5 * v
        d = e * (.10 + 1.9 * arm * (.25 + 1.5 * max(0.0, n - .28)))
        c = math.exp(-(p * p + 3 * z * z) * 110) * 2.0 + math.exp(-p * 8.5) * .55 * v
        pink = max(0.0, _noise(x * 24, y * 24, seed) - .74) * 9 * arm * e
        s = _h(int(math.floor(x * 260)), int(math.floor(y * 260)), 3)
        st = 7.0 * e if s > .985 else 0.0
        dust = max(0.0, _fbm(x * 6 + 20, y * 6 + seed, 1.0, 4) - .44) * 7 * arm * v * (1 - math.exp(-p * 7))
        return 26 * (d * .55 + c * 1.0 + pink + st * .8), 26 * (d * .70 + c * .74 + pink * .35 + st * .85), 26 * (d * 1.15 + c * .42 + pink * .55 + st), 14 * dust + 3 * c
    if k == 56 or k == 58 or k == 59 or k == 60:             # more galaxies that are flat in z: 56 with a bar, 58 without order, 59 ring, 60 bright centre and dust
        p = math.sqrt(x * x + y * y)
        if p > 1:
            return 0.0, 0.0, 0.0, 0.0
        h = .012 + .05 * math.exp(-(p / .18) ** 2)
        v = math.exp(-abs(z) / h) if k != 58 else math.exp(-(z / (.055 + .09 * (1 - p))) ** 2)
        if v < .002 and k != 60:
            return 0.0, 0.0, 0.0, 0.0
        n = _fbm(x * 8 + seed, y * 8 - seed, z * (8 if k == 58 else 24), 4)
        s = 1.0 if _h(int(math.floor(x * 240)), int(math.floor(y * 240)), int(seed * 7)) > .985 else 0.0
        fade = (1 - p) ** .5
        if k == 56:
            b = math.exp(-(x / .30) ** 4 - (y / .055) ** 2)
            a = math.atan2(y, x) + (2.4 + .25 * (seed - 7 * math.floor(seed / 7))) * math.log(max(p, .27) / .27)
            arm = (.5 + .5 * math.cos(2 * a)) ** 3 * min(1.0, max(0.0, (p - .17) * 9))
            d = math.exp(-p * 2.9) * fade * v * (.09 + 1.5 * arm * (.25 + 1.6 * max(0.0, n - .28)))
            c = b * .38 * v + math.exp(-(p * p + 2.6 * z * z) * 130) * 1.3 + math.exp(-p * 10) * .22 * v
            dust = max(0.0, _fbm(x * 6 + 20, y * 6 + seed, 1.0, 4) - .44) * 7 * arm * v
        elif k == 58:
            q = _fbm(x * 2.6 + seed * 3, y * 2.6, 2.0, 3)
            g = max(0.0, 1 - math.sqrt((x + .25 * (q - .5)) ** 2 + (y * 1.5 + .7 * (q - .5)) ** 2) * (1.05 + .5 * q))
            d = g ** 1.3 * v * (.05 + 1.7 * max(0.0, n - .40) + .5 * max(0.0, q - .44)) * .60
            c = math.exp(-((x * .8 + .05) ** 2 + (y * 2.4 - .07) ** 2) * 22) * .16 * v
            arm, dust = 1.2 * g, max(0.0, n - .56) * 5 * v
        elif k == 59:
            e = math.exp(-((p - .80 - .03 * (n - .5)) / .075) ** 2)
            d = e * v * (.10 + 1.0 * max(0.0, n - .26)) * .75 + .012 * v * fade
            c = (math.exp(-(p * p + 2 * z * z) * 90) * 1.5 + math.exp(-p * 9) * .32) * v
            arm, dust = e, 0.0
        else:
            a = math.atan2(y, x) + 9.0 * math.log(p + .10)
            arm = .35 + .65 * (.5 + .5 * math.cos(2 * a)) ** 1.5 * (.4 + n)
            d = math.exp(-p * 3.0) * fade * v * (.16 + .75 * arm * (.3 + 1.2 * max(0.0, n - .25)))
            c = p * p + 2.6 * z * z
            c = math.exp(-c * 190) * .95 + math.exp(-c * 34) * .20
            dust = (math.exp(-((p - .74) / .13) ** 2) * 5 + max(0.0, _fbm(x * 7 + 20, y * 7 + seed, 1.0, 4) - .46) * 8 * arm * (1 - math.exp(-p * 6))) * math.exp(-abs(z) / .014)
        pink = max(0.0, _noise(x * 22 + seed, y * 22, seed) - .74) * (0.0 if k == 60 else 8.0) * arm * d * 1.6
        st = s * d * 5
        return 26 * (d * .62 + c + pink + st * .8), 26 * (d * .74 + c * .76 + pink * .35 + st * .85), 26 * (d * 1.10 + c * .46 + pink * .55 + st), 14 * dust + 3 * c
    if k == 57 or k == 61:                                   # elliptical galaxy: a soft ball of old stars; 61 = with a dark lane of dust
        d = math.sqrt(x * x + y * y * 1.25 + z * z * 1.7)
        if d > 1:
            return 0.0, 0.0, 0.0, 0.0
        e = (math.exp(-d * 6.5) * 1.6 + math.exp(-d * d * 120) * 4.5 + .030 * math.exp(-d * 2.0)) * (1 - d) ** .8
        g = max(0.0, _noise(x * 46, y * 46, z * 46 + seed) - .86) * 6 * math.exp(-d * 3.4) * (1 - d)
        u = 0.0
        if k == 61:
            w = z * .95 + x * .22 + .10 * (_noise(x * 5, y * 5, seed) - .5)
            u = 26 * math.exp(-(w / .055) ** 2) * max(0.0, 1 - 1.5 * math.sqrt(x * x + y * y)) * (.4 + 1.2 * _fbm(x * 9, y * 9, z * 9 + seed, 3))
        return 3.4 * e + 3 * g, 2.9 * e + 2.7 * g, 2.3 * e + 2.3 * g, u + .5 * e
    if k == 52:                                              # nebula
        d = math.sqrt(x * x + y * y * 1.1 + z * z * 1.3)
        if d > 1:
            return 0.0, 0.0, 0.0, 0.0
        q = _fbm(x * 1.6 + seed, y * 1.6, z * 1.6 + time * .02, 3)
        d = d * 1.05 + 1.5 * (.44 - _fbm(x * 2.1 + seed + 9, y * 2.1, z * 2.1, 4)) * min(1.0, d * 1.6)        # torn edges, no ball
        if d > 1:
            return 0.0, 0.0, 0.0, 0.0
        d = max(d, 0.0)
        n = _fbm(x * 3.2 + q * 2.6 + seed, y * 3.2 + q * 2.0, z * 3.2, 5)
        fil = (1 - min(1.0, abs(n - .47) * 9)) ** 3
        e = (1 - d) ** 1.1 * (max(0.0, n - .40) * 2.2 + fil * 1.7) * .62
        core = math.exp(-d * d * 9)
        m = min(1.0, max(0.0, (q - .36) * 4))
        return 2.6 * e * (1.0 * (1 - m) + .25 * m + core * .8), 2.6 * e * (.26 * (1 - m) + .62 * m + core * .8), 2.6 * e * (.42 * (1 - m) + .95 * m + core), 2.2 * e + .6 * max(0.0, q - .5)
    if k == 53:                                              # the cosmic web: galaxies along threads
        d = math.sqrt(x * x + y * y + z * z)
        if d > 1:
            return 0.0, 0.0, 0.0, 0.0
        q = 4.6
        u, v, w = _noise(x * 3 + 3, y * 3, z * 3) - .5, _noise(x * 3, y * 3 + 9, z * 3) - .5, _noise(x * 3, y * 3, z * 3 + 21) - .5
        x1, y1, z1 = x * .80 - y * .48 + z * .36 + .5 * u, x * .60 + y * .64 - z * .48 + .5 * v, y * .60 + z * .80 + .5 * w      # turned and bent: no grid to see
        a = 1 - abs(2 * (_noise(x1 * q + seed, y1 * q, z1 * q) * .72 + .28 * _noise(x1 * 11, y1 * 11, z1 * 11)) - 1)
        b = 1 - abs(2 * (_noise(z1 * q + 40, x1 * q + 17, y1 * q + seed) * .72 + .28 * _noise(y1 * 11, z1 * 11, x1 * 11 + 5)) - 1)
        g = (a * b) ** 9
        n = _noise(x * 60, y * 60, z * 60)
        e = g * (.35 + 3.2 * max(0.0, n - .45)) * min(1.0, (1 - d) * 8)
        hot = (a * b) ** 24
        rim = math.exp(-((d - .975) / .012) ** 2) * .10
        return 7 * e * .75 + 16 * hot * 1.0 + rim * .5, 7 * e * .55 + 16 * hot * .82 + rim * .8, 7 * e * 1.25 + 16 * hot * .6 + rim * 1.6, 1.5 * e
    if k == 54:                                              # a group of stars or galaxies: soft dots, more in the middle
        d = math.sqrt(x * x + y * y + z * z)
        if d > 1:
            return 0.0, 0.0, 0.0, 0.0
        return .0, .0, .0, .0
    p = math.sqrt(x * x + y * y)                             # 55: the orbits of the planets
    if abs(z) > .012 or p > 1:
        return 0.0, 0.0, 0.0, 0.0
    e = 0.0
    for a in (.013, .024, .033, .051, .173, .317, .637, .985):
        w = max(.0035, fp * 1.2)
        e += math.exp(-((p - a) / w) ** 2) * (.0035 / w)
    return 40 * e * .35, 40 * e * .62, 40 * e * 1.0, 0.0


@njit(fastmath=True, cache=True)
def _models(G, Q, ox, oy, oz, dx, dy, dz, best, first):
    """nearest solid part -> distance, cluster, part, normal (in the picture's space). first = any hit is enough (shadow)"""
    hit, part, n0, n1, n2 = -1, -1, 0.0, 0.0, 0.0
    nxt = 0
    while nxt < len(G):                                      # a missed ball: jump over everything in it
        g, nxt = nxt, nxt + 1
        s, k = G[g, 3], G[g, 19]
        if k >= 50:
            continue
        x, y, z = ox - G[g, 0], oy - G[g, 1], oz - G[g, 2]
        # into the space of the model
        lx, ly, lz = (G[g, 4] * x + G[g, 7] * y + G[g, 10] * z) / s, (G[g, 5] * x + G[g, 8] * y + G[g, 11] * z) / s, (G[g, 6] * x + G[g, 9] * y + G[g, 12] * z) / s
        ex, ey, ez = G[g, 4] * dx + G[g, 7] * dy + G[g, 10] * dz, G[g, 5] * dx + G[g, 8] * dy + G[g, 11] * dz, G[g, 6] * dx + G[g, 9] * dy + G[g, 12] * dz
        cx, cy, cz, cr = lx - G[g, 13], ly - G[g, 14], lz - G[g, 15], G[g, 16]
        b = cx * ex + cy * ey + cz * ez
        c = cx * cx + cy * cy + cz * cz - cr * cr
        h = b * b - c
        if h <= 0 or (b > 0 and c > 0):
            if k < 0:
                nxt = g + int(G[g, 18])
            continue
        h = math.sqrt(h)
        if (-b - h) * s > best:
            if k < 0:
                nxt = g + int(G[g, 18])
            continue
        if k < 0:
            continue
        if k == 0:
            for p in range(int(G[g, 17]), int(G[g, 18])):
                t, a, e, f = _part(Q[p], lx, ly, lz, ex, ey, ez)
                if 1e-6 < t and t * s < best:
                    best, hit, part = t * s, g, p
                    n0, n1, n2 = a, e, f
                    if first:
                        return best, hit, part, 0.0, 0.0, 0.0
        else:
            t, end = max(1e-4, -b - h), -b + h
            sd = G[g, 25]
            for _ in range(150):
                d = _sdf(k, lx + ex * t, ly + ey * t, lz + ez * t, sd)
                if d < .0006 + t * 1e-5:
                    break
                t += d
                if t > end or t * s > best:
                    break
            if t < end and t * s < best and d < .004:
                best, hit, part = t * s, g, -2
                if first:
                    return best, hit, part, 0.0, 0.0, 0.0
                x, y, z, w = lx + ex * t, ly + ey * t, lz + ez * t, .0025
                n0 = _sdf(k, x + w, y, z, sd) - _sdf(k, x - w, y, z, sd)
                n1 = _sdf(k, x, y + w, z, sd) - _sdf(k, x, y - w, z, sd)
                n2 = _sdf(k, x, y, z + w, sd) - _sdf(k, x, y, z - w, sd)
                if k == 2 or k == 3 or (k >= 5 and k < 8):        # rough stone: fine grain that only turns the light
                    m = math.sqrt(n0 * n0 + n1 * n1 + n2 * n2) + 1e-12
                    for q, h in ((11.0, .55), (26.0, .50), (58.0, .36)):
                        n0 += m * h * (_noise(x * q + 40, y * q, z * q) - .5)
                        n1 += m * h * (_noise(x * q, y * q + 70, z * q) - .5)
                        n2 += m * h * (_noise(x * q, y * q, z * q + 90) - .5)
                w = 1 / math.sqrt(n0 * n0 + n1 * n1 + n2 * n2 + 1e-30)
                n0, n1, n2 = n0 * w, n1 * w, n2 * w
    if hit >= 0:
        g = hit
        n0, n1, n2 = G[g, 4] * n0 + G[g, 5] * n1 + G[g, 6] * n2, G[g, 7] * n0 + G[g, 8] * n1 + G[g, 9] * n2, G[g, 10] * n0 + G[g, 11] * n1 + G[g, 12] * n2
    return best, hit, part, n0, n1, n2


@njit(cache=True)
def edges(k, seed):
    """lowest, highest point and half width of a marched shape"""
    lo, hi, w = 9.0, -9.0, 0.0
    for i in range(64):
        for j in range(64):
            for m in range(64):
                x, y, z = (i - 31.5) / 26, (j - 31.5) / 26, (m - 31.5) / 26
                if _sdf(k, x, y, z, seed) < 0:
                    lo, hi, w = min(lo, z), max(hi, z), max(w, abs(x))
    return lo, hi, w


PENTA = np.array([(0, a, b * 1.618034) for a in (1, -1) for b in (1, -1)] + [(a, b * 1.618034, 0) for a in (1, -1) for b in (1, -1)] + [(b * 1.618034, 0, a) for a in (1, -1) for b in (1, -1)]) / math.sqrt(1 + 1.618034 ** 2)


@njit(fastmath=True, cache=True)
def _paint(G, Q, g, p, x, y, z, nz):
    """colour of a model at a point of the picture -> r, g, b, shine, own light"""
    s, x, y, z = G[g, 3], x - G[g, 0], y - G[g, 1], z - G[g, 2]
    x, y, z = (G[g, 4] * x + G[g, 7] * y + G[g, 10] * z) / s, (G[g, 5] * x + G[g, 8] * y + G[g, 11] * z) / s, (G[g, 6] * x + G[g, 9] * y + G[g, 12] * z) / s
    if p < 0:
        k = G[g, 19]
        if k == 1:
            return .62, .030, .022, .10, 0.0
        if k == 4:                                           # rock below, snow above and on flat ground
            n = _fbm(x * 9, y * 9, z * 9, 3)
            w = min(1.0, max(0.0, (z + .55 + .7 * (n - .45) + .9 * (nz - .55)) * 3.2))
            a = .10 + .16 * n
            return a * (1 - w) + .86 * w, a * .88 * (1 - w) + .90 * w, a * .76 * (1 - w) + .96 * w, .0, 0.0
        n = .20 + .62 * _fbm(x * 5 + 3, y * 5, z * 5, 6) + .30 * max(0.0, _noise(x * 31, y * 31, z * 31) - .35)
        n *= .62
        return G[g, 22] * n, G[g, 23] * n, G[g, 24] * n, 0.0, 0.0
    q = Q[p]
    r, gg, b, sh, em, pt = q[9], q[10], q[11], q[12], q[13], int(q[14])
    if pt == 1:                                              # windows with light
        u, v = (x + y) * 46, z * 90
        h = _h(int(math.floor(u)), int(math.floor(v)), 7)
        if u - math.floor(u) > .25 and v - math.floor(v) > .35 and h > .45:
            return r + .5 * h, gg + .40 * h, b + .22 * h, sh, .55 * h
    elif pt == 2:                                            # solar cells
        u, v = x * 30 - math.floor(x * 30), (y + z) * 30 - math.floor((y + z) * 30)
        if u < .10 or v < .10:
            return .40, .42, .50, sh, em
    elif pt == 3:                                            # football
        cx, cy, cz = x - q[1], y - q[2], z - q[3]
        m0 = m1 = -2.0
        for i in range(12):
            d = (cx * PENTA[i, 0] + cy * PENTA[i, 1] + cz * PENTA[i, 2]) / q[4]
            if d > m0:
                m0, m1 = d, m0
            elif d > m1:
                m1 = d
        if m0 > .948:
            return .012, .012, .014, sh, em
        if abs(m0 - m1) < .012:
            return .12, .12, .13, sh, em
    elif pt == 4:                                            # crinkled foil
        n = .55 + .9 * _noise(x * 40, y * 40, z * 40)
        return r * n, gg * n, b * n, sh, em
    elif pt == 5:                                            # stone blocks
        v = math.floor(z * 24)
        n = .62 + .6 * _h(int(math.floor((x + y) * 18 + v * .5)), int(v), 2)
        return r * n, gg * n, b * n, sh, em
    elif pt == 6:                                            # living skin
        n = .45 + 1.1 * _fbm(x * 8, y * 8, z * 8, 3)
        return r * n, gg * n, b * n, sh, em
    return r, gg, b, sh, em


@njit(fastmath=True, cache=True)
def _shadow(G, Q, S, B, n, m, px, py, pz, lx, ly, lz, skip):
    """soft shadow of balls and rings, hard shadow of boxes"""
    s = 1.0
    for i in range(n):
        if i == skip or S[i, 4] == GLOW or S[i, 4] == STAR or S[i, 30] < .5:
            continue
        x, y, z, r = S[i, 0] - px, S[i, 1] - py, S[i, 2] - pz, S[i, 3]
        t = x * lx + y * ly + z * lz
        if t <= 0:
            continue
        d = math.sqrt(max(0.0, x * x + y * y + z * z - t * t))
        w = .03 * t + .004 * r
        s = min(s, min(1.0, max(0.0, (d - r + w) / (2 * w))))
    for i in range(m):
        t0, t1 = 1e-4, 1e9
        for k, o, d in ((0, px, lx), (1, py, ly), (2, pz, lz)):
            if abs(d) < 1e-9:
                if o < B[i, k] or o > B[i, k + 3]:
                    t1 = -1.0
                continue
            a, b = (B[i, k] - o) / d, (B[i, k + 3] - o) / d
            t0, t1 = max(t0, min(a, b)), min(t1, max(a, b))
        if t1 > t0 + 1e-6:
            s = 0.0
    if s > 0 and len(G) and _models(G, Q, px, py, pz, lx, ly, lz, 1e9, True)[1] >= 0:
        s = 0.0
    return s


@njit(fastmath=True, cache=True)
def _ringpix(al, rc, S, i, f):
    """colour and cover of the ring at the part f (0 inside, 1 outside)"""
    if S[i, 31] > .5:                                        # thin rings (Uranus)
        a = 0.0
        for k, w in ((.05, .030), (.30, .026), (.52, .026), (.93, .050)):
            a = max(a, math.exp(-((f - k) / w) ** 2))
        return .55, .58, .62, a * .34
    n = len(al)
    x = f * (n - 1)
    k = int(x)
    q = x - k
    k2 = min(n - 1, k + 1)
    a = al[k] * (1 - q) + al[k2] * q
    return rc[k, 0], rc[k, 1], rc[k, 2], a


@njit(fastmath=True, cache=True)
def _land(x, y, E, fine):
    """height of the ground of another world: soft hills, craters of every size, cracks in the ice. fine = smallest thing worth drawing"""
    h, a, f = 0.0, .55, .11
    for k in range(7):
        if 1 / f < fine:
            break
        h += a * (_noise(x * f + 11.3 * k, y * f - 7.1 * k, 3.7 * k + E[39]) - .5)
        f *= 2.3
        a *= .46
    for s in (3.6, 1.3, .5):                                 # one crater in every cell of a grid
        if s < fine * 3 or E[37] <= 0:
            break
        u, v = x / s + 91.7 + E[39], y / s + 17.3
        iu, iv = int(math.floor(u)), int(math.floor(v))
        if _h(iu, iv, int(s * 10)) < E[37]:
            r = .11 + .18 * _h(iu, iv, int(s * 10) + 1) ** 2
            d = math.sqrt((u - iu - .5 - .2 * (_h(iu, iv, int(s * 10) + 2) - .5)) ** 2 + (v - iv - .5 - .2 * (_h(iu, iv, int(s * 10) + 3) - .5)) ** 2) / r
            if d < 1.35:
                h += s * r * (.34 * (min(1.0, d * d) - 1) + .15 * math.exp(-((d - 1) / .16) ** 2))
    return h


@njit(fastmath=True, cache=True)
def _bowls(x, y, E):
    """the big craters: real holes with a raised edge"""
    h = 0.0
    for s in (70.0, 19.0):
        u, v = x / s + 91.3 + E[39] * 3.1, y / s + 17.3
        iu, iv = int(math.floor(u)), int(math.floor(v))
        if _h(iu, iv, int(s)) < E[37] * 1.6:
            r = .11 + .15 * _h(iu, iv, int(s) + 1) ** 2         # never over the border of its cell
            d = math.sqrt((u - iu - .5 - .2 * (_h(iu, iv, int(s) + 2) - .5)) ** 2 + (v - iv - .5 - .2 * (_h(iu, iv, int(s) + 3) - .5)) ** 2) / r
            if d < 1.53:
                q = min(1.0, d)
                h += s * r * (.20 * (q * q * q - 1) + .075 * math.exp(-((d - 1) / .17) ** 2))
    return h


@njit(fastmath=True, cache=True)
def _cracks(x, y, E, w):
    """long lines in the ice: 0 = none, 1 = in the middle of one"""
    q = 0.0
    for s in (60.0, 21.0):
        a = .035 + w / s
        d = abs(_noise(x / s + 5, y / s * .6 + 2, s + E[39]) - .5) / a
        if d < 2.5:
            q = max(q, math.exp(-d * d) * .035 / a)
    return q


@njit(fastmath=True, cache=True)
def _rise(x, y, E):
    """the big shapes of the ground: flat around us, mountains far away"""
    d = math.sqrt(x * x + y * y)
    a = min(1.0, max(0.0, (d - 25) / 260))
    h = 2.6 * (_noise(x * .035 + 5, y * .035, E[39]) - .5) * min(1.0, d / 30)
    if E[37] > 0 and d < 700:
        h += _bowls(x, y, E) * min(1.0, max(0.0, (d - 5) / 9))
    if a > 0:
        n = _noise(x * .0085 + 9, y * .0085, E[39] + 2.5)
        q = 1.08 - math.sqrt((2 * _noise(x * .021, y * .021 + 4, E[39] + 4.5) - 1) ** 2 + .012)      # narrow tops, a little round
        p = _noise(x * .07 + 3, y * .07, E[39] + 6.5)
        h += a * E[36] * 620 * (max(0.0, n - .30) * (.55 + .75 * q * q) + .07 * (p - .5))
    return h


HA, HR, H0, H1, EYE = 8192, 1536, math.log(.5), math.log(1700.0), 3.4  # the land is worked out once: directions x distances. We always stand at (0, 0, EYE)


@njit(parallel=True, fastmath=True, cache=True)
def _bake(E):
    """0 = height, 1 = the steepest view so far on the way out (what stands in front hides what is behind), 2 = sunlight"""
    T = np.empty((3, HR, HA + 1), np.float32)
    for i in prange(HA):
        a = 6.283185307179586 * i / HA
        c, s, m = math.cos(a), math.sin(a), -1e9
        g1 = g2 = -1e9
        for j in range(HR):
            d = math.exp(H0 + (H1 - H0) * j / (HR - 1))
            h = _rise(d * c, d * s, E)
            g = (h - EYE) / d
            m = max(m, g)
            if j > 1 and g1 > g2 and g1 >= g:                # the true top between two points
                m = max(m, g1 + (g - g2) ** 2 / (8 * (2 * g1 - g - g2) + 1e-12))
            g2, g1 = g1, g
            T[0, j, i], T[1, j, i] = h, m
    for j in prange(HR):
        T[0, j, HA], T[1, j, HA] = T[0, j, 0], T[1, j, 0]
    lx, ly, lz = E[0], E[1], E[2]
    for i in prange(HA):
        a = 6.283185307179586 * i / HA
        c, s = math.cos(a), math.sin(a)
        for j in range(HR):
            d = math.exp(H0 + (H1 - H0) * j / (HR - 1))
            x, y, z = d * c, d * s, T[0, j, i]
            u, w = .25 + d * .01, 1.0                        # hills and crater walls throw shadows
            for _ in range(26):
                q = z + .02 + lz * u - _hills(x + lx * u, y + ly * u, T)
                w = min(w, .5 + q / (.05 * u + .02))
                if w <= 0 or u > 900:
                    break
                u *= 1.3
            T[2, j, i] = max(0.0, min(1.0, w))
    for j in prange(HR):
        T[2, j, HA] = T[2, j, 0]
    return T


@njit(fastmath=True, cache=True)
def _hills(x, y, T, k=0):
    """height of the land (k = 2: the sunlight there), from the table"""
    v = (.5 * math.log(x * x + y * y + 1e-9) - H0) / (H1 - H0) * (HR - 1)
    v = min(max(v, 0.0), HR - 1.001)
    u = math.atan2(y, x) / 6.283185307179586
    u = (u + 1.0 if u < 0 else u) * HA
    u = min(max(u, 0.0), HA - .001)
    i, j = int(u), int(v)
    u, v = u - i, v - j
    return (T[k, j, i] * (1 - u) + T[k, j, i + 1] * u) * (1 - v) + (T[k, j + 1, i] * (1 - u) + T[k, j + 1, i + 1] * u) * v


@njit(fastmath=True, cache=True)
def _walk(dx, dy, dz, T):
    """where this ray from our eye meets the land (or -1)"""
    q = math.sqrt(dx * dx + dy * dy)
    if q < 1e-4:
        return -1.0 if dz > 0 else EYE
    m = dz / q
    u = math.atan2(dy, dx) / 6.283185307179586
    u = min(max((u + 1.0 if u < 0 else u) * HA, 0.0), HA - .001)
    i = int(u)
    u -= i
    a, b = 0, HR - 1
    if T[1, b, i] * (1 - u) + T[1, b, i + 1] * u < m:
        return 1700.0 if m < 0 else -1.0
    if T[1, 0, i] * (1 - u) + T[1, 0, i + 1] * u >= m:       # straight down to our feet
        return min(.5, -EYE / min(-1e-6, m)) / q
    while b - a > 1:
        c = (a + b) >> 1
        if T[1, c, i] * (1 - u) + T[1, c, i + 1] * u < m:
            a = c
        else:
            b = c
    f0, f1 = T[1, a, i] * (1 - u) + T[1, a, i + 1] * u, T[1, b, i] * (1 - u) + T[1, b, i + 1] * u
    v = a + (m - f0) / max(1e-12, f1 - f0)
    return math.exp(H0 + (H1 - H0) * v / (HR - 1)) / q


@njit(fastmath=True, cache=True)
def _trace(G, Q, S, T, B, E, LT, data, tab, al, rc, ox, oy, oz, dx, dy, dz, px):
    """one ray -> colour (linear light), number of the thing that was hit"""
    n, m = len(S), len(B)
    R = G_ = L = 0.0
    thr, thg, thb, first = 1.0, 1.0, 1.0, -1
    lx, ly, lz = E[0], E[1], E[2]
    path = 0.0
    for depth in range(3):
        best, hit = 1e12, -1
        for i in range(n):
            x, y, z, r = ox - S[i, 0], oy - S[i, 1], oz - S[i, 2], S[i, 3]
            if S[i, 4] == HOLE:
                r *= 7.0
            b = x * dx + y * dy + z * dz
            c = x * x + y * y + z * z - r * r
            if S[i, 4] == GLOW:
                continue
            h = b * b - c
            if h <= 0:
                continue
            t = -b - math.sqrt(h)
            if S[i, 4] == CUT:                               # a quarter is taken out (in front of us, on the right): we see the layers
                u, w = x + dx * t, y + dy * t
                if t < 0:
                    u, w = x, y
                if u > 0 and w < 0:
                    t2 = 1e12
                    if dy > 1e-9:
                        q = -y / dy
                        u, w = x + dx * q, z + dz * q
                        if q > 1e-6 and u > 0 and u * u + w * w < r * r:
                            t2 = q
                    if dx < -1e-9:
                        q = -x / dx
                        u, w = y + dy * q, z + dz * q
                        if 1e-6 < q < t2 and u < 0 and u * u + w * w < r * r:
                            t2 = q
                    t = t2
            if t < 1e-6 and S[i, 4] == HOLE:
                t = 1e-6 if c < 0 and depth == 0 else 1e12
            if 1e-6 < t < best and S[i, 30] > .02:
                best, hit = t, i
        if E[15] == 2 and depth == 0:
            t = _walk(dx, dy, dz, LT)
            if 0 < t < best:
                best, hit = t, 5000
        box, bn = -1, 0
        for i in range(m):
            t0, t1, ax = 1e-5, 1e12, 0
            for k, o, d in ((0, ox, dx), (1, oy, dy), (2, oz, dz)):
                if abs(d) < 1e-12:
                    if o < B[i, k] or o > B[i, k + 3]:
                        t1 = -1.0
                    continue
                a, b = (B[i, k] - o) / d, (B[i, k + 3] - o) / d
                if min(a, b) > t0:
                    t0, ax = min(a, b), k
                t1 = min(t1, max(a, b))
            if t1 > t0 > 2e-5 and t0 < best:
                best, hit, box, bn = t0, 1000 + i, i, ax
        mg = mp = -1
        mx = my = mz = 0.0
        if len(G):
            t, mg, mp, mx, my, mz = _models(G, Q, ox, oy, oz, dx, dy, dz, best, False)
            if mg >= 0:
                best, hit, box = t, 10000 + mg * 1000 + (mp % 1000), -1
        if E[6] > 0 and dz < -1e-9 and E[15] != 2:
            t = -oz / dz
            if 1e-6 < t < best:
                best, hit, box = t, 5000, -1
        for i in range(n):                                   # light around things: only what is not hidden behind something
            if S[i, 4] != GLOW and S[i, 22] <= 0:
                continue
            x, y, z, r = ox - S[i, 0], oy - S[i, 1], oz - S[i, 2], S[i, 3]
            b = x * dx + y * dy + z * dz
            c = x * x + y * y + z * z - r * r
            if S[i, 4] == GLOW:                              # only light, nothing solid
                t = -b
                if 0 < t < best:
                    d2 = (c + r * r - b * b) / (r * r)
                    if d2 < 12:
                        k = S[i, 18] * (math.exp(-d2 * 9) * 3 + math.exp(-d2 * 1.3) * .25)
                        R, G_, L = R + thr * k * S[i, 15], G_ + thg * k * S[i, 16], L + thb * k * S[i, 17]
                continue
            h = b * b - c
            if h <= 0:
                if S[i, 4] != HOLE and 0 < -b < best:                # the air or the corona around the ball
                    d = math.sqrt(max(0.0, r * r - h)) / r - 1
                    if S[i, 4] == STAR and d < .20 and r / (path - b) > .05:      # flames at the edge of a near star
                        t = -b
                        q = 1 / (r * (1 + d))
                        nx, ny, nz = (x + dx * t) * q, (y + dy * t) * q, (z + dz * t) * q
                        w = E[16] * .10
                        a = _noise(nx * 5 + 40, ny * 5 + w, nz * 5)                    # where the flames are high
                        q = _noise(nx * 34 + d * 20, ny * 34 + w * 3, nz * 34 - d * 14) * .6 + _noise(nx * 90 - d * 30, ny * 90, nz * 90 + w * 5) * .4
                        q = (1 - abs(2 * q - 1)) ** 5                                 # thin threads
                        k = S[i, 22] * 2.6 * q * math.exp(-d / (.010 + .055 * a * a)) * (1 - d * 5) ** 2
                        R, G_, L = R + thr * k * S[i, 19], G_ + thg * k * S[i, 20] * .8, L + thb * k * S[i, 21] * .7
                    if S[i, 22] > 0 and d < .30:
                        k = S[i, 22] * math.exp(-d * 34)
                        lit = 1.0
                        if S[i, 4] == PLANET:
                            t = -b
                            nx, ny, nz = (x + dx * t) / r, (y + dy * t) / r, (z + dz * t) / r
                            lit = max(0.0, .15 + .95 * (nx * lx + ny * ly + nz * lz))
                        R, G_, L = R + thr * k * lit * S[i, 19], G_ + thg * k * lit * S[i, 20], L + thb * k * lit * S[i, 21]
                continue
        for i in range(n):                                   # rings: thin, seen through
            if S[i, 24] <= 0:
                continue
            nx, ny, nz = S[i, 8], S[i, 11], S[i, 14]
            q = dx * nx + dy * ny + dz * nz
            if abs(q) < 1e-6:
                continue
            t = ((S[i, 0] - ox) * nx + (S[i, 1] - oy) * ny + (S[i, 2] - oz) * nz) / q
            if t <= 1e-6 or t >= best:
                continue
            x, y, z = ox + dx * t - S[i, 0], oy + dy * t - S[i, 1], oz + dz * t - S[i, 2]
            d = math.sqrt(x * x + y * y + z * z)
            if S[i, 23] < d < S[i, 24]:
                cr, cg, cb, a = _ringpix(al, rc, S, i, (d - S[i, 23]) / (S[i, 24] - S[i, 23]))
                a *= S[i, 30]
                b = x * lx + y * ly + z * lz                 # the shadow of the planet on its ring
                w = math.sqrt(max(0.0, d * d - b * b)) / S[i, 3]
                sh = 1.0 if b > 0 else min(1.0, max(.03, (w - .97) / .06))
                k = E[5] * (.30 + .55 * abs(lx * nx + ly * ny + lz * nz)) * sh * S[i, 28] * a
                R, G_, L = R + thr * k * cr * S[i, 25], G_ + thg * k * cg * S[i, 26], L + thb * k * cb * S[i, 27]
                thr, thg, thb = thr * (1 - a), thg * (1 - a), thb * (1 - a)
        nxt = 0
        while nxt < len(G):                                  # light in space (clouds, galaxies): collected on the way
            g, nxt = nxt, nxt + 1
            if G[g, 19] < 50:
                if G[g, 19] < 0:
                    nxt = g + int(G[g, 18])
                continue
            s, k = G[g, 3], G[g, 19]
            x, y, z = ox - G[g, 0], oy - G[g, 1], oz - G[g, 2]
            x, y, z = (G[g, 4] * x + G[g, 7] * y + G[g, 10] * z) / s, (G[g, 5] * x + G[g, 8] * y + G[g, 11] * z) / s, (G[g, 6] * x + G[g, 9] * y + G[g, 12] * z) / s
            ex, ey, ez = G[g, 4] * dx + G[g, 7] * dy + G[g, 10] * dz, G[g, 5] * dx + G[g, 8] * dy + G[g, 11] * dz, G[g, 6] * dx + G[g, 9] * dy + G[g, 12] * dz
            b = x * ex + y * ey + z * ez
            h = b * b - (x * x + y * y + z * z - 1)
            if h <= 0:
                continue
            h = math.sqrt(h)
            t0, t1 = max(0.0, -b - h), min(-b + h, best / s)
            flat = k == 51 or k == 56 or k == 58 or k == 59 or k == 60
            if flat or k == 55:                              # flat things: only the thin layer counts
                w = .30 if flat else .012
                if abs(ez) > 1e-6:
                    a, c = (-w - z) / ez, (w - z) / ez
                    t0, t1 = max(t0, min(a, c)), min(t1, max(a, c))
                elif abs(z) > w:
                    continue
            if t1 <= t0:
                continue
            ns = 48 if flat or k == 57 or k == 61 else 30 if k > 50 and k != 55 else 30 if k == 50 else 6
            st = (t1 - t0) / ns
            j = _h(int(dx * 1e5), int(dz * 1e5), int(dy * 1e5)) * .8 + .1
            for i in range(ns):
                t = t0 + (i + j) * st
                cr, cg, cb, a = _light(k, x + ex * t, y + ey * t, z + ez * t, G[g, 20], G[g, 25], path * px / s)
                R, G0, L = R + thr * cr * st * G[g, 21] * G[g, 22], G_ + thg * cg * st * G[g, 21] * G[g, 23], L + thb * cb * st * G[g, 21] * G[g, 24]
                G_ = G0
                a = math.exp(-a * st * G[g, 21])
                thr, thg, thb = thr * a, thg * a, thb * a
        if depth == 0:
            first = hit
        if E[15] == 2 and hit < 0:                           # the sky of this world
            q = max(0.0, dz)
            k = math.exp(-q * 5.5)
            R, G_, L = R + thr * (E[30] * k + E[33] * (1 - k)), G_ + thg * (E[31] * k + E[34] * (1 - k)), L + thb * (E[32] * k + E[35] * (1 - k))
        if hit < 0:
            r, g, b = _sky(data, tab, E, dx, dy, dz, px)
            return R + thr * r, G_ + thg * g, L + thb * b, first
        path += best
        x, y, z = ox + dx * best, oy + dy * best, oz + dz * best
        if hit == 5000:                                      # the floor
            dist = path
            fres = (1 + dz) ** 4                             # flat view = strong mirror
            if E[15] == 2:                                   # solid ground
                e = max(.012, dist * px * 1.6)
                f = e * 2.2
                h, a = _land(x, y, E, f), min(1.0, 60 / (dist + 1)) * .75 + .25
                q = max(e, dist * .009)
                h0 = _hills(x, y, LT)
                nx = -(_land(x + e, y, E, f) - h) / e * a - (_hills(x + q, y, LT) - h0) / q
                ny = -(_land(x, y + e, E, f) - h) / e * a - (_hills(x, y + q, LT) - h0) / q
                sl = math.sqrt(nx * nx + ny * ny)
                q = 1 / math.sqrt(nx * nx + ny * ny + 1)
                nx, ny, nz = nx * q, ny * q, q
                s = max(0.0, nx * lx + ny * ly + nz * lz)
                if s > 0:
                    s *= _shadow(G, Q, S, B, n, m, x, y, z + .01, lx, ly, lz, -1)
                    s *= _hills(x, y, LT, 2)
                q = .62 + .5 * _noise(x * .23, y * .23, 8 + E[39]) + .25 * (_noise(x * 2.9, y * 2.9, 5.0) if f < .3 else .5) - .18 * min(1.0, sl)
                k = (E[5] * s + E[4] * (1 + nz)) * q
                w = _cracks(x, y, E, dist * px * 2) * E[38] if E[38] > 0 else 0.0
                cr, cg, cb = E[7] * (1 - .55 * w), E[18] * (1 - .72 * w), E[19] * (1 - .82 * w)
                f = math.exp(-dist / E[9]) if E[30] + E[31] + E[32] > .03 else 1.0
                return R + thr * (cr * k * f + E[30] * (1 - f)), G_ + thg * (cg * k * f + E[31] * (1 - f)), L + thb * (cb * k * f + E[32] * (1 - f)), first
            if E[15] > 0:                                    # the sea at night
                k = 1.0 / (1 + dist * .012)
                q = E[16]
                sx = (_noise(x * .55 + q * .5, y * .35, q * .4) - .5) + .5 * (_noise(x * 1.7, y * 1.3 + q, q * .7) - .5) + .3 * (_noise(x * 5, y * 4, q * 1.3) - .5)
                sy = (_noise(x * .5, y * .4 + 31 + q * .3, q * .4) - .5) + .5 * (_noise(x * 1.6 + 7, y * 1.4, q * .8) - .5) + .3 * (_noise(x * 5 + 9, y * 4, q * 1.2) - .5)
                nx, ny, nz = -sx * .16 * k - sx * .012, -sy * .16 * k - sy * .03, 1.0
                q = 1 / math.sqrt(nx * nx + ny * ny + 1)
                nx, ny, nz = nx * q, ny * q, q
                q = dx * nx + dy * ny + dz * nz
                dx, dy, dz = dx - 2 * q * nx, dy - 2 * q * ny, dz - 2 * q * nz
                if dz < .002:
                    dz = .002
                q = 1 / math.sqrt(dx * dx + dy * dy + dz * dz)
                dx, dy, dz = dx * q, dy * q, dz * q
                k = .10 + .85 * max(0.0, 1 - dz) ** 4
                R, G_, L = R + thr * .0015, G_ + thg * .004, L + thb * .008
                thr, thg, thb = thr * k * .9, thg * k * .96, thb * k
                px = px * 4 + .004
            else:
                s = _shadow(G, Q, S, B, n, m, x, y, 1e-5, lx, ly, lz, -1)
                f = 1 / (1 + (dist / E[9]) ** 2)
                k = (E[5] * max(0.0, lz) * s * .55 + E[4]) * f
                fr, fg, fb = E[7] * k, E[18] * k, E[19] * k
                if E[17] > 0:                                # lanes of light
                    w = max(.012 * E[17], dist * px * .8)
                    u = (y + E[25]) / E[17]                 # the lines are the borders of the lanes
                    u = (u - math.floor(u + .5)) * E[17]
                    q = 1.0 if abs(y) < E[25] else 0.0
                    if E[26] < x < E[27]:
                        q *= math.exp(-(u / w) ** 2) * min(1.0, .012 * E[17] / w + .15)
                    else:
                        q = 0.0
                    if E[26] < x < E[27] and abs(y) < E[25]:                   # a line across every 4 lanes: we feel the speed
                        u4 = (x / (4 * E[17]) - math.floor(x / (4 * E[17]) + .5)) * 4 * E[17]
                        q += .45 * math.exp(-(u4 / w) ** 2) * min(1.0, .012 * E[17] / w + .15)
                    if E[27] < x < E[27] + E[17] * .8 and abs(y) < E[25]:      # chequered finish line
                        c = (int(math.floor((x - E[27]) / (E[17] * .2))) + int(math.floor(y / (E[17] * .2)))) & 1
                        fr, fg, fb = fr + c * .5, fg + c * .5, fb + c * .5
                    fr, fg, fb = fr + q * E[21], fg + q * E[22], fb + q * E[23]
                R, G_, L = R + thr * (fr + (1 - f) * E[12]), G_ + thg * (fg + (1 - f) * E[13]), L + thb * (fb + (1 - f) * E[14])      # far away the floor becomes sky
                k = (E[8] + (1 - E[8]) * fres * .6) * f
                thr, thg, thb = thr * k, thg * k, thb * k
                dz = -dz
            ox, oy, oz = x, y, 1e-5
            if thr + thg + thb < .01:
                return R, G_, L, first
            continue
        if box >= 0:
            q = B[box]
            nx = ny = nz = 0.0
            if bn == 0:
                nx = -1.0 if dx > 0 else 1.0
            elif bn == 1:
                ny = -1.0 if dy > 0 else 1.0
            else:
                nz = -1.0 if dz > 0 else 1.0
            s = max(0.0, nx * lx + ny * ly + nz * lz)
            if s > 0:
                s *= _shadow(G, Q, S, B, n, 0, x, y, z, lx, ly, lz, -1)
            k = E[5] * s * .5 + E[4] * 2.5
            e, w = 0, max(.012, 1.2 * path * px)             # light on the edges
            for a, b, c in ((0, x, 0), (1, y, 0), (2, z, 0)):
                if min(b - q[a], q[a + 3] - b) < w:
                    e += 1
            e = 1.0 if e >= 2 else 0.0
            R, G_, L = R + thr * (k * q[6] + e * q[9]), G_ + thg * (k * q[7] + e * q[10]), L + thb * (k * q[8] + e * q[11])
            c = -(dx * nx + dy * ny + dz * nz)
            f = q[12] * (.35 + .65 * (1 - c) ** 3)
            thr, thg, thb = thr * f, thg * f, thb * f
            dx, dy, dz = dx + 2 * c * nx, dy + 2 * c * ny, dz + 2 * c * nz
            ox, oy, oz = x + nx * 1e-4, y + ny * 1e-4, z + nz * 1e-4
            if thr + thg + thb < .02:
                return R, G_, L, first
            continue
        if hit >= 10000:
            cr, cg, cb, sh, em = _paint(G, Q, mg, mp, x, y, z, mz)
            if mx * dx + my * dy + mz * dz > 0:
                mx, my, mz = -mx, -my, -mz
            s = max(0.0, mx * lx + my * ly + mz * lz)
            q = (3e-3 if mp < 0 else 1e-4) * G[mg, 3]
            if s > 0:
                s *= _shadow(G, Q, S, B, n, m, x + mx * q, y + my * q, z + mz * q, lx, ly, lz, -1)
            c = max(0.0, -(mx * dx + my * dy + mz * dz))
            k = E[5] * s * .80 + .030 + .075 * max(0.0, mz * .5 + .5) + .05 * c      # the lamp, and a soft light from above and from us
            hx, hy, hz = lx - dx, ly - dy, lz - dz
            q = 1 / math.sqrt(hx * hx + hy * hy + hz * hz + 1e-12)
            sp = max(0.0, (mx * hx + my * hy + mz * hz) * q) ** 70 * s * ((.25 if mp >= 0 else 0.0) + 2.2 * sh)           # stone does not shine
            w = .10 * (1 - c) ** 3
            R, G_, L = R + thr * (cr * (k + em * 3) + sp + w * cr), G_ + thg * (cg * (k + em * 3) + sp + w * cg), L + thb * (cb * (k + em * 3) + sp + w * cb)
            f = sh * (.25 + .75 * (1 - c) ** 4)
            if f < .02:
                return R, G_, L, first
            thr, thg, thb = thr * f, thg * f, thb * f
            dx, dy, dz = dx + 2 * c * mx, dy + 2 * c * my, dz + 2 * c * mz
            q = 1e-4 * G[mg, 3]
            ox, oy, oz = x + mx * q, y + my * q, z + mz * q
            continue
        i = hit
        r = S[i, 3]
        if S[i, 4] == HOLE:                                  # light is bent: small steps around the black hole
            qx, qy, qz = (x - S[i, 0]) / r, (y - S[i, 1]) / r, (z - S[i, 2]) / r
            vx, vy, vz = dx, dy, dz
            hx, hy, hz = qy * vz - qz * vy, qz * vx - qx * vz, qx * vy - qy * vx
            h2 = hx * hx + hy * hy + hz * hz
            ux, uy, uz = S[i, 6], S[i, 9], S[i, 12]
            wx, wy, wz = S[i, 7], S[i, 10], S[i, 13]
            nx, ny, nz = S[i, 8], S[i, 11], S[i, 14]
            old = qx * nx + qy * ny + qz * nz
            dead = False
            for _ in range(420):
                d2 = qx * qx + qy * qy + qz * qz
                d = math.sqrt(d2)
                if d < 1.01:
                    dead = True
                    break
                if d > 7.02 and qx * vx + qy * vy + qz * vz > 0:
                    break
                st = .035 * d if d < 3 else .055 * d
                a = -1.5 * h2 / (d2 * d2 * d)
                vx, vy, vz = vx + a * qx * st, vy + a * qy * st, vz + a * qz * st
                gx, gy, gz = qx + vx * st, qy + vy * st, qz + vz * st
                new = gx * nx + gy * ny + gz * nz
                if old * new < 0:                            # through the glowing disc
                    k = old / (old - new)
                    ax, ay, az = qx + (gx - qx) * k, qy + (gy - qy) * k, qz + (gz - qz) * k
                    e = math.sqrt(ax * ax + ay * ay + az * az)
                    if 2.4 < e < 6.4:
                        a1, a2 = ax * ux + ay * uy + az * uz, ax * wx + ay * wy + az * wz
                        ph = math.atan2(a2, a1) - E[16] * 2.2 * (3 / e) ** 1.5
                        w = _noise(e * 7.0, math.cos(ph) * 3 + 9, math.sin(ph) * 3 + 9) * .6 + _noise(e * 16.0, math.cos(ph) * 7 + 30, math.sin(ph) * 7 + 30) * .4
                        f = min(1.0, (e - 2.4) / .35) * min(1.0, (6.4 - e) / 2.6)
                        s = (-a2 * (vx * ux + vy * uy + vz * uz) + a1 * (vx * wx + vy * wy + vz * wz)) / e
                        k = f * (.35 + 1.1 * w) * (3.0 / e) ** 2.2 * S[i, 18] * max(.12, 1 - .75 * s) ** 2.6
                        c = min(1.0, (e - 2.4) / 3.2)
                        R, G_, L = R + thr * k * S[i, 15], G_ + thg * k * S[i, 16] * (1 - .55 * c), L + thb * k * S[i, 17] * (1 - .80 * c)
                        k = 1 - min(.92, f * (.5 + .6 * w))
                        thr, thg, thb = thr * k, thg * k, thb * k
                qx, qy, qz, old = gx, gy, gz, new
            if dead or thr + thg + thb < .01:
                return R, G_, L, first
            k = 1 / math.sqrt(vx * vx + vy * vy + vz * vz)
            if E[6] > 0 and E[15] == 0 and dz * vz < 0:      # above the line of the floor stays sky, below it stays floor: no grey dome around the hole
                vz = -vz
            dx, dy, dz = vx * k, vy * k, vz * k
            ox, oy, oz = S[i, 0] + qx * r, S[i, 1] + qy * r, S[i, 2] + qz * r
            if oz < 0:
                oz = 1e-5
            continue
        nx, ny, nz = (x - S[i, 0]) / r, (y - S[i, 1]) / r, (z - S[i, 2]) / r
        if S[i, 4] == CUT:
            q = math.sqrt(nx * nx + ny * ny + nz * nz)
            if q < .999999 and (abs(ny) < 1e-7 or abs(nx) < 1e-7):        # the inside
                j, w = 0, path * px / r
                while j < int(E[40]) - 1 and q < E[42 + 6 * (j + 1)]:
                    j += 1
                a = 42 + 6 * j                               # outer radius, colour, light, grain
                cr, cg, cb, em, gr = E[a + 1], E[a + 2], E[a + 3], E[a + 4], E[a + 5]
                lo = E[a + 6] if j < int(E[40]) - 1 else 0.0
                u = (q - lo) / max(1e-9, E[a] - lo)          # 0 = lower end of the layer, 1 = its top
                f, v, k = .0, 1.0, 5.0
                for _ in range(16):                          # the same rough stone at every distance
                    if k * w > .45:
                        break
                    if k * w > .004:
                        g0 = min(1.0, (k * w - .004) * 60) * min(1.0, (.45 - k * w) * 6)
                        f += g0 * (_noise(nx * k + 3, ny * k, nz * k + 9) - .5)
                        v += g0
                    k *= 2.1
                f = f / v ** .5 * 1.9
                k = (.78 + .30 * u) * (1 + gr * f)
                d = min((E[a] - q), (q - lo) if lo > 0 else 1.0) / max(w * 2.2, 1e-12)
                k *= .45 + .55 * min(1.0, d)                 # a thin dark line between two layers
                s = E[5] * (.42 if abs(ny) < 1e-7 else .22) + E[4] + em * (1.1 - .35 * u) * (1 + .5 * f)
                return R + thr * cr * k * s, G_ + thg * cg * k * s, L + thb * cb * k * s, first * 50 + j
        c = max(.02, -(dx * nx + dy * ny + dz * nz))
        if S[i, 4] == METAL:
            s = max(0.0, nx * lx + ny * ly + nz * lz)
            k = E[5] * s * .25 + .05
            hx, hy, hz = lx - dx, ly - dy, lz - dz
            q = 1 / math.sqrt(hx * hx + hy * hy + hz * hz)
            sp = max(0.0, (nx * hx + ny * hy + nz * hz) * q) ** 180 * 6
            R, G_, L = R + thr * (k * S[i, 15] + sp), G_ + thg * (k * S[i, 16] + sp), L + thb * (k * S[i, 17] + sp)
            f = .55 + .45 * (1 - c) ** 4
            thr, thg, thb = thr * f * S[i, 15], thg * f * S[i, 16], thb * f * S[i, 17]
            q = 2 * c
            dx, dy, dz = dx + q * nx, dy + q * ny, dz + q * nz
            ox, oy, oz = x + nx * 1e-4 * r, y + ny * 1e-4 * r, z + nz * 1e-4 * r
            continue
        a, b, e = S[i, 6] * nx + S[i, 9] * ny + S[i, 12] * nz, S[i, 7] * nx + S[i, 10] * ny + S[i, 13] * nz, S[i, 8] * nx + S[i, 11] * ny + S[i, 14] * nz
        k = T[i]
        fp = path * px / (r * math.sqrt(c))
        if k >= 0:
            u, v = math.atan2(b, a) / 6.2831853 + .5, math.acos(max(-1.0, min(1.0, e))) / 3.14159265
            lod = math.log2(max(1e-9, tab[k, 0, 1] / 6.2831853 * fp))
            cr, cg, cb = _tex(data, tab, k, u, v, lod)
        else:
            u = v = lod = 0.0
            cr = cg = cb = .8
        cr, cg, cb = cr * S[i, 15], cg * S[i, 16], cb * S[i, 17]
        vis = S[i, 30]
        if S[i, 4] == STAR:
            q = E[16] * .25                                  # the surface boils slowly
            f = _noise(a * 9 + q, b * 9, e * 9) * .6 + _noise(a * 26, b * 26 + q * 2, e * 26) * .4
            k = S[i, 18] * (.35 + .75 * c ** .5) * (.62 + .75 * f)
            w = (1 - c) ** 3
            R, G_, L = R + thr * vis * k * (cr + w * .5 * S[i, 19]), G_ + thg * vis * k * (cg + w * .5 * S[i, 20]), L + thb * vis * k * (cb + w * .5 * S[i, 21])
        else:
            if S[i, 29] > 0 and k >= 0 and lod < 5:           # hills and craters: light and dark parts of the map tilt the ground
                du = max(1.0, 2 ** lod) / tab[k, 0, 1]
                sn = math.sqrt(max(1e-4, 1 - e * e))
                g0 = _tex(data, tab, k, u + du, v, lod)[1] - _tex(data, tab, k, u - du, v, lod)[1]
                g1 = _tex(data, tab, k, u, v + du * 2, lod)[1] - _tex(data, tab, k, u, v - du * 2, lod)[1]
                ex, ey = -b / sn, a / sn                     # east
                q = S[i, 29]
                tx, ty, tz = -q * g0 * ex, -q * g0 * ey, 0.0
                sxx, syy, szz = e * a / sn, e * b / sn, -sn  # south
                tx, ty, tz = tx - q * g1 * sxx, ty - q * g1 * syy, tz - q * g1 * szz
                nx, ny, nz = nx + S[i, 6] * tx + S[i, 7] * ty + S[i, 8] * tz, ny + S[i, 9] * tx + S[i, 10] * ty + S[i, 11] * tz, nz + S[i, 12] * tx + S[i, 13] * ty + S[i, 14] * tz
                q = 1 / math.sqrt(nx * nx + ny * ny + nz * nz)
                nx, ny, nz = nx * q, ny * q, nz * q
            s = nx * lx + ny * ly + nz * lz
            s = max(0.0, s + .03) / 1.03
            if s > 0:
                s *= _shadow(G, Q, S, B, n, m, x, y, z, lx, ly, lz, i)
                if S[i, 24] > 0:                             # the shadow of the ring on the planet
                    px2, py2, pz2 = S[i, 8], S[i, 11], S[i, 14]
                    q = lx * px2 + ly * py2 + lz * pz2
                    if abs(q) > 1e-4:
                        t = ((S[i, 0] - x) * px2 + (S[i, 1] - y) * py2 + (S[i, 2] - z) * pz2) / q
                        if t > 0:
                            w = math.sqrt((x + lx * t - S[i, 0]) ** 2 + (y + ly * t - S[i, 1]) ** 2 + (z + lz * t - S[i, 2]) ** 2)
                            if S[i, 23] < w < S[i, 24]:
                                s *= 1 - .85 * _ringpix(al, rc, S, i, (w - S[i, 23]) / (S[i, 24] - S[i, 23]))[3]
            k = E[5] * s * S[i, 18]
            w = (1 - c) ** 3 * S[i, 22] * (.15 + s) * 1.1    # blue air at the edge
            R += thr * vis * (cr * (k * E[24] + E[4]) + w * S[i, 19])
            G_ += thg * vis * (cg * (k * E[28] + E[4]) + w * S[i, 20])
            L += thb * vis * (cb * (k * E[29] + E[4]) + w * S[i, 21])
        if vis > .98:
            return R, G_, L, first
        thr, thg, thb = thr * (1 - vis), thg * (1 - vis), thb * (1 - vis)      # a ball that fades in or out
        q = 2 * c * r
        ox, oy, oz = x + dx * q * 1.001, y + dy * q * 1.001, z + dz * q * 1.001
    return R, G_, L, first


@njit(parallel=True, fastmath=True, cache=True)
def _render(G, Q, S, T, B, E, LT, data, tab, al, rc, C, W, H, more):
    im, who = np.zeros((H, W, 3), np.float32), np.zeros((H, W), np.int32)
    ox, oy, oz, tf = C[0], C[1], C[2], C[12]
    px = 2 * tf / H
    for j in prange(H):
        for i in range(W):
            u, v = (i + .5 - W / 2) * px, (H / 2 - j - .5) * px
            dx, dy, dz = C[9] + u * C[3] + v * C[6], C[10] + u * C[4] + v * C[7], C[11] + u * C[5] + v * C[8]
            q = 1 / math.sqrt(dx * dx + dy * dy + dz * dz)
            r, g, b, w = _trace(G, Q, S, T, B, E, LT, data, tab, al, rc, ox, oy, oz, dx * q, dy * q, dz * q, px)
            im[j, i, 0], im[j, i, 1], im[j, i, 2], who[j, i] = r, g, b, w
    out = im.copy()
    for j in prange(H):                                      # only edges and strong steps get more rays
        for i in range(W):
            a = im[j, i]
            l0 = a[0] + a[1] + a[2]
            step = False
            for q4 in range(4):
                y, x = int(j) + (-1 if q4 == 0 else 1 if q4 == 1 else 0), int(i) + (-1 if q4 == 2 else 1 if q4 == 3 else 0)
                if 0 <= y < H and 0 <= x < W:
                    l1 = im[y, x, 0] + im[y, x, 1] + im[y, x, 2]
                    if who[y, x] != who[j, i] or abs(l1 - l0) > (.30 if E[15] == 2 and who[j, i] == 5000 else .10) * (l0 + l1) + .02:
                        step = True
                        break
            if not step:
                continue
            r = g = b = 0.0
            for k in range(more):
                u, v = (i + ((k + .5) / more) - W / 2) * px, (H / 2 - j - ((k * .61803399 + .3) % 1.0)) * px
                dx, dy, dz = C[9] + u * C[3] + v * C[6], C[10] + u * C[4] + v * C[7], C[11] + u * C[5] + v * C[8]
                q = 1 / math.sqrt(dx * dx + dy * dy + dz * dz)
                c = _trace(G, Q, S, T, B, E, LT, data, tab, al, rc, ox, oy, oz, dx * q, dy * q, dz * q, px)
                r, g, b = r + min(c[0], 6.0), g + min(c[1], 6.0), b + min(c[2], 6.0)
            out[j, i, 0], out[j, i, 1], out[j, i, 2] = r / more, g / more, b / more
    return out


def camera(c):
    p, t = np.array(c["pos"], float), np.array(c["look"], float)
    f = (t - p) / np.linalg.norm(t - p)
    r = np.cross(f, (0, 0, 1.0))
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    if c.get("roll"):
        a = math.radians(c["roll"])
        r, u = r * math.cos(a) + u * math.sin(a), u * math.cos(a) - r * math.sin(a)
    return np.concatenate([p, r, u, f, [math.tan(math.radians(c["fov"]) / 2)]])


def project(C, p, W, H):
    """a point in the world -> x, y in the picture, pixels per unit there (0 = behind us)"""
    d = np.asarray(p, float) - C[:3]
    z = d @ C[9:12]
    if z <= 1e-9:
        return 0, 0, 0
    k = H / (2 * C[12] * z)
    return W / 2 + (d @ C[3:6]) * k, H / 2 - (d @ C[6:9]) * k, k


def picture(F, M, W, H, more=8):
    """-> linear light, H x W x 3"""
    lights = [b[1] for b in F["balls"] if isinstance(b[0], str) and b[0] == "light"]
    if lights:                                               # photos, clusters, dust and haze are added to the finished picture
        from cosmos import glow
        rest = [b for b in F["balls"] if not (isinstance(b[0], str) and b[0] == "light")]
        solid = [(b[0][0:3], b[0][3] * (2.5 if b[0][4] == HOLE else 1.0)) for b in rest if not isinstance(b[0], str)]
        solid += [(b[1][0][0, 0:3], b[1][0][0, 3] * .92) for b in rest if isinstance(b[0], str) and 1 < b[1][0][0, 19] < 50]
        return glow.add(picture(dict(F, balls=rest), M, W, H, more), lights, solid, F["cam"], W, H)
    e = dict(ENV, **F.get("env", {}))
    l = np.array(e["light"], float)
    l /= np.linalg.norm(l)
    E = np.zeros(130)
    E[0:3], E[4], E[5], E[6], E[7], E[8], E[9], E[10], E[11] = l, e["ambient"], e["sun"], e["floor"], e["floorcol"][0], e["mirror"], e["fade"], e["sky"], e["stars"]
    E[12:15], E[15], E[16], E[17] = e["glow"], e["water"], e["time"], e["lane"] if e["lanes"] else 0
    E[18], E[19], E[20], E[21:24], E[24], E[28], E[29] = e["floorcol"][1], e["floorcol"][2], e["turn"], e["lanecol"], *e["suncol"]
    E[25], E[26], E[27] = e["lanes"] * e["lane"] / 2 + 1e-3, e["start"], e["finish"]
    if e.get("ground"):                                      # standing on another world
        E[15], E[30:33], E[33:36], E[36], E[37], E[38], E[39] = 2, e["air"], e["zenith"], e["hills"], e["craters"], e["cracks"], e["seed"]
    if e.get("layers"):                                      # the inside of a planet that is cut open: (outer radius, colour, light, grain), from outside to the center
        E[40] = len(e["layers"])
        for i, (q, c, l, g) in enumerate(e["layers"]):
            E[42 + 6 * i], E[43 + 6 * i:46 + 6 * i], E[46 + 6 * i], E[47 + 6 * i] = q, c, l, g
    balls, mod = [b for b in F["balls"] if not isinstance(b[0], str)], [b[1] for b in F["balls"] if isinstance(b[0], str)]
    S = np.array([q for q, _ in balls]).reshape(-1, NS)
    T = np.array([M.id.get(t, -1) if t else -1 for _, t in balls], np.int64)
    Gs, Qs, n = [], [], 0
    for g, q in mod:                                         # all models in one list
        g = g.copy()
        g[g[:, 19] == 0, 17:19] += n
        n += len(q)
        Gs.append(g)
        Qs.append(q)
    G, Q = np.concatenate(Gs) if Gs else np.zeros((0, NG)), np.concatenate(Qs) if n else np.zeros((1, NP))
    B = np.array(F.get("boxes") or np.zeros((0, NB))).reshape(-1, NB)
    global LAND
    k = tuple(E[36:40]) + tuple(E[0:3]) if e.get("ground") else None
    if k != LAND[0]:
        LAND = (k, _bake(E) if k else np.zeros((3, 1, 1), np.float32))
    return _render(G, Q, S, T, B, E, LAND[1], M.data, M.table, M.alpha, M.ringcol, camera(F["cam"]), W, H, more)


CURVE = None
LAND = (None, np.zeros((3, 1, 1), np.float32))


@njit(parallel=True, fastmath=True, cache=True)
def _tone(im, g, curve, ex, bl, vig):
    """adds the glow (small picture g), darker corners, film curve"""
    H, W = im.shape[0], im.shape[1]
    h, w = g.shape[0], g.shape[1]
    out = np.empty((H, W, 3), np.uint8)
    for j in prange(H):
        v = min(max((j + .5) * h / H - .5, 0.0), h - 1.001)
        v0 = int(v)
        fv = v - v0
        yy = (2 * (j + .5) / H - 1) ** 2
        for i in range(W):
            u = min(max((i + .5) * w / W - .5, 0.0), w - 1.001)
            u0 = int(u)
            fu = u - u0
            d = 1 - vig * min(1.0, ((2 * (i + .5) / W - 1) ** 2 + yy) / 2) ** 1.3
            n = (_h(i, int(j), 5) - .5) * .9                 # a trace of grain: no steps in dark skies
            for c in range(3):
                q = (g[v0, u0, c] * (1 - fu) + g[v0, u0 + 1, c] * fu) * (1 - fv) + (g[v0 + 1, u0, c] * (1 - fu) + g[v0 + 1, u0 + 1, c] * fu) * fv
                q = (im[j, i, c] * ex + q * bl) * d
                if not q > 0:
                    q = 0.0
                q = curve[int(min(65535.0, q * 4095.9))] + n + .5
                out[j, i, c] = int(min(255.0, max(0.0, q)))
    return out


def develop(im, exposure=1.0, bloom=.10, vignette=.22):
    """linear light -> picture: glow around bright things, film curve, darker corners"""
    global CURVE
    H, W = im.shape[:2]
    w = 480
    s = cv2.resize(np.minimum(im * np.float32(exposure), 8.0), (w, w * H // W), interpolation=cv2.INTER_AREA)
    s = np.maximum(np.nan_to_num(s) - .75, 0)
    g = cv2.GaussianBlur(s, (0, 0), 3) * .5 + cv2.GaussianBlur(s, (0, 0), 10) * .3 + cv2.GaussianBlur(s, (0, 0), 34) * .35
    if CURVE is None:
        x = np.linspace(0, 16, 65536)
        CURVE = (np.clip((x * (2.51 * x + .03)) / (x * (2.43 * x + .59) + .14), 0, 1) ** (1 / 2.2) * 255).astype(np.float32)
    return _tone(im, g.astype(np.float32), CURVE, exposure, bloom * 6, vignette)
