"""Light in open space, added to the picture of ray.py: real telescope photos of nebulae and galaxies, star clusters and galaxy clusters made of
thousands of points, dust that flies past, and a soft coloured haze. One entry in the list of balls: ("light", dict(kind=..., pos=..., r=...))."""
import math
import os

import cv2
import numpy as np
from numba import njit

from cosmos import ray as R

_P, _C = {}, {}
LIN = ((np.arange(256) / 255.0) ** 2.2).astype(np.float32)


def smooth(a, b, x):
    x = np.clip((x - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


def field(n, seed, k=5):
    """soft clouds, 0..1, n x n"""
    rng, out = np.random.default_rng(seed), np.zeros((n, n), np.float32)
    for i in range(k):
        m = 3 * 2 ** i + 2
        out += cv2.resize(rng.random((m, m)).astype(np.float32), (n, n), interpolation=cv2.INTER_CUBIC) * .5 ** i
    out -= out.min()
    return out / out.max()


_BIG = {}


def photo(name, full, large=True):
    """-> smaller copies of (colour in linear light, cover), and a map of the depth: bright parts stand in front"""
    if name not in _P:
        im = cv2.imread(os.path.join(R.TEX, "n_" + name + ".jpg"))
        if im is None:
            raise RuntimeError(f"photo {name} is missing")
        im = LIN[cv2.cvtColor(im, cv2.COLOR_BGR2RGB)]
        n = im.shape[0]
        g = (np.arange(n, dtype=np.float32) + .5) / n * 2 - 1
        x, y = np.meshgrid(g, g)
        d = np.sqrt(x * x + y * y)
        if full:                                             # the cloud goes on outside of the photo: an edge like a cloud, no circle and no corner
            lum = cv2.GaussianBlur(im.max(2), (0, 0), n * .035)
            lum /= lum.max() + 1e-6
            q = d + .46 * (cv2.resize(field(256, sum(map(ord, name))), (n, n), interpolation=cv2.INTER_CUBIC) - .5) - .16 * lum
            a = 1 - smooth(.40, .98, q)
            a *= 1 - smooth(.70, .985, np.maximum(abs(x), abs(y)))
        else:
            a = 1 - smooth(.72, .99, np.maximum(d * .97, np.maximum(abs(x), abs(y))))
            im = im * a[..., None]
            a = a * smooth(.012, .16, cv2.GaussianBlur(im.max(2), (0, 0), n * .006))      # the dark sky of the photo is clear: no dark disc
        im = np.dstack([im if not full else im * a[..., None], a]).astype(np.float32)
        h = cv2.GaussianBlur(cv2.resize(im[..., :3].max(2), (128, 128), interpolation=cv2.INTER_AREA), (0, 0), 3)
        row = [im]
        while row[-1].shape[0] > 40:
            row.append(cv2.resize(row[-1], None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA))
        _P[name] = [q.copy() for q in row if q.shape[0] <= 460], (h / (h.max() + 1e-6)).astype(np.float32)
        _BIG[name] = row                                     # the large copies need much memory: only the last five photos keep them
        while len(_BIG) > 5:
            _BIG.pop(next(iter(_BIG)))
    if large and name not in _BIG:
        del _P[name]
        return photo(name, full, large)
    return (_BIG[name] if large else _P[name][0]), _P[name][1]


def _photo(im, q, x, y, s, keep):
    """x, y = middle in pixels, s = half size in pixels"""
    x, y, s = float(x), float(y), float(s * q.get("span", 1.0))
    H, W = im.shape[:2]
    x0, x1, y0, y1 = max(0, int(x - s)), min(W, int(x + s) + 2), max(0, int(y - s)), min(H, int(y + s) + 2)
    if s < .8 or x1 <= x0 or y1 <= y0:
        return
    row, deep = photo(q["photo"], q.get("full", False), s > 170)
    i = 0
    while i < len(row) - 1 and row[i].shape[0] > 2.6 * s:
        i += 1
    src, t, c = row[i], q.get("turn", 0.0), q.get("yaw", 0.0)
    n = src.shape[0]
    u, v = np.meshgrid((np.arange(x0, x1, dtype=np.float32) + .5 - x) / s, (np.arange(y0, y1, dtype=np.float32) + .5 - y) / s)
    a, b, c = math.cos(t), math.sin(t), float(c)
    u, v = a * u - b * v, b * u + a * v
    u = u / math.cos(c)
    if abs(c) > 1e-4:                                        # seen a little from the side: near parts move more than far ones
        d = cv2.remap(deep, (u + 1) * 64 - .5, (v + 1) * 64 - .5, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        u = u - (d - .35) * math.tan(c) * .22
    z = cv2.remap(src, (u + 1) * n / 2 - .5, (v + 1) * n / 2 - .5, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    k = keep[y0:y1, x0:x1, None] if keep is not None else 1.0
    a = z[..., 3:] * k * q.get("alpha", 1.0)
    im[y0:y1, x0:x1] = im[y0:y1, x0:x1] * (1 - a * .93) + z[..., :3] * (k * q.get("power", 1.5) * q.get("alpha", 1.0))


@njit(fastmath=True, cache=True)
def _dots(im, X, Y, S, C):
    """every point is a small soft spot; a spot smaller than a pixel keeps its light"""
    H, W = im.shape[0], im.shape[1]
    for i in range(len(X)):
        s = S[i]
        p = 1.0
        if s < .62:
            p = (s / .62) ** 2
            s = .62
        m = 2.6 * s + 1
        x0, x1, y0, y1 = max(0, int(X[i] - m)), min(W - 1, int(X[i] + m) + 1), max(0, int(Y[i] - m)), min(H - 1, int(Y[i] + m) + 1)
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                k = p * math.exp(-((x + .5 - X[i]) ** 2 + (y + .5 - Y[i]) ** 2) / (s * s))
                if k > .002:
                    im[y, x, 0] += k * C[i, 0]
                    im[y, x, 1] += k * C[i, 1]
                    im[y, x, 2] += k * C[i, 2]


STARCOL = np.array([(.62, .76, 1.25), (.85, .92, 1.1), (1.1, 1.0, .85), (1.25, .88, .55), (1.3, .62, .34)])


def _web(n, seed, seeds=46, sharp=.050):
    """the real pattern of the universe: galaxies stand in threads and knots, with large empty bubbles between them"""
    from scipy.spatial import cKDTree
    rng, out = np.random.default_rng(seed), []
    t = cKDTree(rng.uniform(-1.25, 1.25, (seeds, 3)))
    while sum(map(len, out)) < n:
        p = rng.uniform(-1, 1, (60000, 3))
        p = p[(p ** 2).sum(1) < 1]
        d = t.query(p, 4)[0]
        w = np.exp(-(d[:, 2] - d[:, 0]) / sharp) + 2.5 * np.exp(-(d[:, 3] - d[:, 0]) / (sharp * 1.2))       # the same way to three bubbles = a thread, to four = a knot
        out.append(np.c_[p, w][rng.random(len(p)) < w * .9])
    return np.concatenate(out)[:n]


def cloud(key):
    """-> places in a ball of radius 1, colours, sizes (in parts of the radius)"""
    if key in _C:
        return _C[key]
    rng = np.random.default_rng(sum(map(ord, key)) * 31)
    ball = lambda n: (lambda v: v / np.linalg.norm(v, axis=1)[:, None])(rng.standard_normal((n, 3)))           # noqa: E731
    if key == "pleiades":                                    # the nine bright sisters where they really stand in the sky, and about 1,000 small stars
        S9 = np.array([(0, 0, 1.0), (-.40, .03, .80), (.48, .02, .72), (.34, .36, .78), (.20, -.30, .74), (.43, .52, .60), (-.40, .14, .45), (.66, .22, .42), (.24, .62, .40)])
        p = np.c_[S9[:, 0] * .8, rng.uniform(-.25, .25, 9), S9[:, 1] * .8 - .1]
        q = ball(900) * rng.random((900, 1)) ** .75
        P = np.concatenate([p, q])
        C = np.concatenate([np.array([(.50, .72, 1.35)]) * S9[:, 2:] * 2.6, STARCOL[rng.integers(0, 5, 900)] * rng.uniform(.15, .8, (900, 1))])
        S = np.r_[S9[:, 2] * .030, rng.uniform(.0025, .006, 900)]
        H = np.array([(.10, .24, .62)]) * .16 * S9[:, 2:]    # blue dust that shines around the bright ones
        P, C, S = np.concatenate([P, p]), np.concatenate([C, H]), np.r_[S, S9[:, 2] * .24]
    elif key == "virgocluster":                              # about 1,500 galaxies: knots around the giants M87, M86 and M49
        c = np.array([(0, 0, 0), (-.16, .1, .06), (.05, -.1, -.52), (.42, .2, .18)])
        i = rng.choice(4, 1500, p=(.5, .2, .18, .12))
        P = c[i] + ball(1500) * (rng.random((1500, 1)) ** 1.3) * np.array((.95, .5, .45, .4))[i][:, None]
        P = P[np.linalg.norm(P, axis=1) < 1]
        C = np.array([(1.25, .92, .62), (1.1, 1.0, .9), (.75, .88, 1.2)])[rng.choice(3, len(P), p=(.55, .3, .15))] * rng.uniform(.2, 1.1, (len(P), 1))
        S = rng.uniform(.005, .012, len(P))
        P, C, S = np.concatenate([P, c, c]), np.concatenate([C, np.array([(1.5, 1.1, .7)] * 4) * 1.5, np.array([(.5, .34, .18)] * 4) * .18]), np.r_[S, (.030, .024, .028, .018), (.30, .18, .2, .15)]
    elif key in ("laniakea", "virgosuper"):                  # rivers of galaxies that run together at one place
        lan = key == "laniakea"
        mid, L = (np.array((-.10, 0, -.02)) if lan else np.array((.0, 0, .05))), []
        for _ in range(95 if lan else 34):
            e = ball(1)[0] * np.array((1.0, .66, .84)) * rng.uniform(.72, 1.0)
            b = mid + (e - mid) * rng.uniform(.25, .5) + ball(1)[0] * .22                                      # every river bends and meets others on its way
            t = np.sort(rng.random(int(rng.uniform(60, 190) * (1 if lan else 1.3)))) ** .8
            x = (1 - t)[:, None] ** 2 * e + 2 * (t * (1 - t))[:, None] * b + (t ** 2)[:, None] * mid
            L.append(np.c_[x + rng.standard_normal(x.shape) * (.006 + .030 * (1 - t))[:, None], t])
        q = np.concatenate(L)
        P, t = q[:, :3], q[:, 3:]
        C = (np.array([(.25, .50, 1.35)]) * (1 - t) + np.array([(1.45, .74, .30)]) * t) * rng.uniform(.25, 1.0, (len(P), 1))
        S = rng.uniform(.0035, .0075, len(P))
        C = C * (.20 if lan else .30)
        P, C, S = np.concatenate([P, [mid, mid]]), np.concatenate([C, [(1.3, .85, .5), (.13, .07, .03)]]), np.r_[S, .03, .30]
        P, C, S = np.concatenate([P, P[::5]]), np.concatenate([C, C[::5] * .035]), np.r_[S, np.full(len(P[::5]), .07)]
    elif key == "void":                                      # almost nothing inside: only a few galaxies, the others stand around it
        a, b = ball(5200) * rng.normal(.93, .045, (5200, 1)), ball(60) * rng.random((60, 1)) ** .5 * .78
        w = np.array([(math.sin(5 * p[0] + 2 * p[2]) + math.sin(6 * p[2] - 3 * p[1]) + math.sin(7 * p[1] + p[0])) for p in a])
        a = a[rng.random(len(a)) < np.clip(.5 + .33 * w, .04, 1)]
        P = np.concatenate([a, b])
        C = np.array([(1.2, .80, .55), (.70, .82, 1.25), (1.1, 1.0, .9)])[rng.integers(0, 3, len(P))] * rng.uniform(.25, 1.0, (len(P), 1))
        S = rng.uniform(.0045, .010, len(P))
    else:                                                    # the whole visible universe
        q = _web(46000, 7)
        P, w = q[:, :3], np.clip(q[:, 3:] / 2.6, 0, 1)
        C = (np.array([(.34, .40, 1.15)]) * (1 - w) + np.array([(1.5, .86, .50)]) * w) * rng.uniform(.25, 1.0, (len(P), 1)) * (.12 + .62 * w)
        S = rng.uniform(.0026, .0052, len(P))
        P, C, S = np.concatenate([P, P[::9]]), np.concatenate([C, C[::9] * .05]), np.r_[S, np.full(len(P[::9]), .034)]
        e = ball(9000)                                       # the edge: the oldest light
        P, C, S = np.concatenate([P, e * 1.0]), np.concatenate([C, np.array([(.9, .42, .22)]) * rng.uniform(.03, .22, (9000, 1))]), np.r_[S, np.full(9000, .006)]
    _C[key] = P.astype(np.float64), C.astype(np.float64), S.astype(np.float64)
    return _C[key]


def _cloud(im, q, C, W, H):
    P, col, S = cloud(q["cloud"])
    p = P @ np.asarray(q["rot"]).T * q["r"] + np.asarray(q["pos"], float) - C[:3]
    z = p @ C[9:12]
    k = H / (2 * C[12] * np.maximum(z, 1e-6))
    x, y = W / 2 + (p @ C[3:6]) * k, H / 2 - (p @ C[6:9]) * k
    ok = (z > .05) & (x > -W * .3) & (x < W * 1.3) & (y > -H * .3) & (y < H * 1.3)
    near = np.clip(1.25 - .55 * (z - z.mean()) / max(q["r"], 1e-6), .45, 2.0)
    size = S * q["r"] * k
    f = np.minimum(1.0, (q["r"] * H / 6.0 / max(H * .10, 1)) ** .5) if q["r"] * k.mean() < H * .10 else 1.0      # small in the picture: not one white spot
    _dots(im, x[ok], y[ok], size[ok], (col * near[:, None] * q.get("power", 1.5) * q.get("alpha", 1.0) * f)[ok])


_D = np.random.default_rng(5).uniform(-1, 1, (900, 3))
_DC = STARCOL[np.random.default_rng(6).integers(0, 5, 900)] * np.random.default_rng(7).uniform(.08, .7, (900, 1)) ** 1.6


def _dust(im, q, W, H, keep):
    """small far suns that fly to us or away from us while the picture zooms: one sees that the step is a large one"""
    lay = np.zeros((H, W, 3), np.float32)
    n = len(_D) // 6
    for j in range(6):
        u = (q["zoom"] * .42 + j / 6) % 1.0                  # 0 = far and small, 1 = passes us
        s = .16 * 14 ** u
        a = math.sin(math.pi * u) ** 1.2
        p = _D[j * n:(j + 1) * n]
        d = q.get("drift", 0.0)
        x, y = W / 2 + (p[:, 0] * s + d * s) * W * .5, H * .47 + p[:, 1] * s * W * .5
        _dots(lay, x, y, np.full(n, H * (.0006 + .0011 * u)) * (.7 + .6 * abs(p[:, 2])), _DC[j * n:(j + 1) * n] * a * q.get("power", 1.0))
    im += lay * keep[..., None] if keep is not None else lay


_F = {}


def _haze(im, q, W, H, keep):
    """soft clouds of light far behind, in the colour of the thing we look at"""
    k = q.get("seed", 1)
    if k not in _F:
        a, b = field(160, k, 4), field(160, k + 1, 4)
        _F[k] = np.clip(a * 1.25 - .22, 0, 1) ** 1.6, np.clip(b * 1.25 - .25, 0, 1) ** 1.6
    w, h = 320, 320 * H // W
    t = q.get("time", 0.0)
    out = np.zeros((h, w, 3), np.float32)
    for f, c, sp in zip(_F[k], (q["color"], q["color2"]), (.0009, -.0006)):
        u, v = np.meshgrid(np.linspace(.14, .80, w, dtype=np.float32) + sp * t + .05 * math.sin(t * .011), np.linspace(.20, .70, h, dtype=np.float32) + .03 * math.cos(t * .013))
        u = abs((u + 1) % 2 - 1)
        out += cv2.remap(f.astype(np.float32), (u * 159).astype(np.float32), (v * 159).astype(np.float32), cv2.INTER_CUBIC)[..., None] * np.array(c, np.float32)
    if q.get("sun"):                                         # a star lights the space around it
        x, y, r, c = q["sun"]
        X, Y = np.meshgrid((np.arange(w) + .5) / w * W, (np.arange(h) + .5) / h * H)
        d = np.sqrt((X - x) ** 2 + (Y - y) ** 2) / max(r, 1)
        out += (.34 * np.exp(-np.maximum(d - 1, 0) * 2.6) + .10 * np.exp(-np.maximum(d - 1, 0) * .8))[..., None].astype(np.float32) * np.array(c, np.float32)
    out = np.maximum(cv2.resize(out, (W, H), interpolation=cv2.INTER_CUBIC), 0)
    im += out * (keep[..., None] if keep is not None else 1.0)


def mask(balls, C, W, H, far=None):
    """0 where a solid ball stands (nearer than far): light of things behind it does not shine through"""
    m = None
    for p, r in balls:
        x, y, k = R.project(C, p, W, H)
        z = (np.asarray(p, float) - C[:3]) @ C[9:12]
        if k <= 0 or r * k < .7 or (far is not None and z > far):
            continue
        m = np.ones((H, W), np.float32) if m is None else m
        if r / max(z, 1e-6) > .10:                           # large and near: its outline is no circle around its middle, so every line of sight is tested
            d = np.asarray(p, float) - C[:3]
            a, b, t = float(d @ C[3:6]), float(d @ C[6:9]), 2 * C[12] / H
            X, Y = ((np.arange(W, dtype=np.float32) + .5 - W / 2) * t)[None], ((H / 2 - np.arange(H, dtype=np.float32) - .5) * t)[:, None]
            along = (X * a + Y * b + z) / np.sqrt(X * X + Y * Y + 1)
            side = np.sqrt(np.maximum(a * a + b * b + z * z - along * along, 0))
            m *= np.where(along > 0, np.clip((side - r) / (z * t) + .5, 0, 1), 1).astype(np.float32)
            continue
        if -r * k < x < W + r * k and -r * k < y < H + r * k:
            q = r * k * math.sqrt(1 + (r / max(z, 1e-6)) ** 2 * .5)
            cv2.circle(m, (int(x * 16), int(y * 16)), int(max(1, q) * 16), 0.0, -1, cv2.LINE_AA, 4)
    return m


def add(im, lights, balls, cam, W, H):
    """balls = [(place, radius)] of the solid things"""
    C = R.camera(cam)
    back = mask(balls, C, W, H) if any(q["kind"] in ("dust", "haze") for q in lights) else None
    for q in lights:
        if q["kind"] == "haze":
            q = dict(q)
            if q.get("sun"):
                p, r, c = q["sun"]
                x, y, k = R.project(C, p, W, H)
                q["sun"] = (x, y, r * k, c) if k > 0 else None
            _haze(im, q, W, H, back)
        elif q["kind"] == "dust":
            _dust(im, q, W, H, back)
    eye = lambda q: (np.asarray(q["pos"], float) - C[:3]) @ C[9:12]                                            # noqa: E731
    for q in sorted([q for q in lights if q["kind"] in ("photo", "cloud")], key=eye, reverse=True):
        x, y, k = R.project(C, q["pos"], W, H)
        if k <= 0:
            continue
        if q["kind"] == "photo":
            _photo(im, q, x, y, q["r"] * k, mask(balls, C, W, H, eye(q)))
        else:
            _cloud(im, q, C, W, H)
    return im
