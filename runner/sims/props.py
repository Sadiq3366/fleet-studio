"""Painted objects for the simulations: every prop is drawn once, large and anti-aliased, then scaled and rotated."""
import math

import cv2
import numpy as np

_C = {}


def _new(n):
    return np.zeros((n, n, 4), np.float32)


def _done(im, size):
    im = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)
    a = im[..., 3:4]
    rgb = np.where(a > 1, im[..., :3] * 255.0 / np.maximum(a, 1), 0)
    return np.clip(np.concatenate([rgb, a], 2), 0, 255).astype(np.uint8)


def _fill(im, pts, col):
    cv2.fillPoly(im, [np.round(np.asarray(pts) * 16).astype(np.int32)], (*[float(c) for c in col], 255.0), cv2.LINE_AA, 4)


def _disc(im, c, r, col, t=-1):
    cv2.circle(im, (int(c[0] * 16), int(c[1] * 16)), int(r * 16), (*[float(x) for x in col], 255.0), t, cv2.LINE_AA, 4)


def _ring(n, k, r0, r1, c, phase=0.0):
    """points of a wheel with k teeth"""
    p = []
    for i in range(k):
        a = 2 * math.pi * i / k + phase
        s = 2 * math.pi / k
        for f, r in r1:
            p.append((c + r * r0 * math.cos(a + f * s), c + r * r0 * math.sin(a + f * s)))
    return p


def mix(a, b, t):
    return tuple(float(x) * (1 - t) + float(y) * t for x, y in zip(a, b))


def saw(size, col):
    n, c = 720, 360
    im = _new(n)
    _fill(im, _ring(n, 22, 350, [(0, 0.86), (0.55, 1.0), (0.62, 0.86)], c), (205, 212, 224))
    yy, xx = np.mgrid[0:n, 0:n] - c
    a = np.arctan2(yy, xx)
    sheen = 0.78 + 0.22 * np.cos(a * 2 + 0.6) ** 2 + 0.10 * np.cos(a * 6)        # brushed steel
    im[..., :3] *= sheen[..., None]
    _disc(im, (c, c), 262, (120, 128, 142), 5)
    for i in range(5):
        q = 2 * math.pi * i / 5
        _disc(im, (c + 185 * math.cos(q), c + 185 * math.sin(q)), 34, (18, 20, 26))
    _disc(im, (c, c), 108, mix(col, (0, 0, 0), 0.35))
    _disc(im, (c, c), 92, col)
    _disc(im, (c, c), 34, (235, 238, 245))
    _disc(im, (c, c), 18, (70, 76, 90))
    return _done(im, size)


def gear(size, col, teeth=14, hole=0):
    n, c = 480, 240
    im = _new(n)
    prof = [(0.0, 0.86), (0.12, 1.0), (0.38, 1.0), (0.5, 0.86)]
    _fill(im, _ring(n, teeth, 236, prof, c), mix(col, (0, 0, 0), 0.45))
    _fill(im, _ring(n, teeth, 226, prof, c), col)
    _disc(im, (c, c), 172, mix(col, (0, 0, 0), 0.28))
    _disc(im, (c, c), 158, mix(col, (255, 255, 255), 0.12))
    k = 5 + hole % 3
    for i in range(k):
        q = 2 * math.pi * i / k
        _disc(im, (c + 100 * math.cos(q), c + 100 * math.sin(q)), 150 / k + 6, mix(col, (0, 0, 0), 0.72))
    _disc(im, (c, c), 46, mix(col, (0, 0, 0), 0.4))
    _disc(im, (c, c), 30, mix(col, (255, 255, 255), 0.45))
    return _done(im, size)


def balloon(size, col):
    n = 360
    im = _new(n)
    _fill(im, [(168, 322), (192, 322), (200, 345), (160, 345)], mix(col, (0, 0, 0), 0.3))
    a = np.linspace(0, 2 * math.pi, 80)
    _fill(im, np.stack([180 + 150 * np.cos(a), 168 + 160 * np.sin(a) + 8 * np.sin(a) ** 3], 1), col)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    d = np.hypot((xx - 130) / 150, (yy - 110) / 160)
    sh = np.clip(1.22 - 0.5 * d, 0.5, 1.3)[..., None]
    im[..., :3] = np.clip(im[..., :3] * sh + np.clip(0.35 - d, 0, 1)[..., None] * 420 * (im[..., 3:4] / 255), 0, 255)
    return _done(im, size)


def popcorn(size, seed):
    n, c = 300, 150
    im = _new(n)
    r = np.random.default_rng(seed)
    a0 = r.uniform(0, 6.28)
    blobs = [(c + 72 * math.cos(a0 + k * 1.257), c + 72 * math.sin(a0 + k * 1.257), r.uniform(56, 76)) for k in range(5)] + [(c, c, 78)]
    for x, y, q in blobs:
        _disc(im, (x, y), q, (214, 170, 96))
    for x, y, q in blobs:
        _disc(im, (x - 3, y - 4), q - 8, (255, 238, 196))
    for x, y, q in blobs:
        _disc(im, (x - q * 0.2, y - q * 0.25), q * 0.5, (255, 252, 238))
    _disc(im, (c + 10, c + 12), 20, (200, 130, 50))
    return _done(im, size)


def gem(size, col, sides):
    n, c = 360, 180
    im = _new(n)
    if sides > 10:                                              # the final prize: a rainbow disc
        import colorsys
        for k in range(48):
            q = [c, c], *[[c + 172 * math.cos(2 * math.pi * (k + f) / 48), c + 172 * math.sin(2 * math.pi * (k + f) / 48)] for f in (0, 1.1)]
            _fill(im, q, [255 * v for v in colorsys.hsv_to_rgb(k / 48, 0.85, 1)])
        _disc(im, (c, c), 170, (255, 255, 255), 8)
        return _done(im, size)
    ang = [2 * math.pi * k / sides - math.pi / 2 for k in range(sides)]
    P = np.array([(c + 172 * math.cos(a), c + 172 * math.sin(a)) for a in ang])
    Q = c + (P - c) * 0.58
    for k in range(sides):
        m = (ang[k] + math.pi / sides)
        lit = 0.5 - 0.5 * math.sin(m + 0.6)
        _fill(im, [P[k], P[(k + 1) % sides], Q[(k + 1) % sides], Q[k]], mix(mix(col, (0, 0, 0), 0.45), mix(col, (255, 255, 255), 0.35), lit))
    _fill(im, Q, mix(col, (255, 255, 255), 0.1))
    return _done(im, size)


def pin(size, col):
    n = 300
    im = _new(n)
    y = np.linspace(0, 1, 60)
    w = 24 + 22 * np.sin(np.clip(y / 0.28, 0, 1) * math.pi) ** 1 * (y < 0.28) + (y >= 0.28) * 44 * np.sin(np.clip((y - 0.28) / 0.72, 0, 1) * math.pi) ** 0.9
    w[0], w[-1] = 10, 24
    yy = 12 + y * 276
    _fill(im, np.vstack([np.stack([150 + w, yy], 1), np.stack([150 - w, yy], 1)[::-1]]), (250, 248, 255))
    sh = np.clip(1.1 - np.abs(np.arange(n) - 135) / 130, 0.55, 1)[None, :, None]
    im[..., :3] *= sh
    for q in (88, 104):
        band = im[q:q + 8]
        band[band[..., 3] > 128, :3] = col
    return _done(im, size)


def get(kind, size, *a):
    """cached sprite; sizes are rounded so a growing object reuses pictures."""
    size = max(4, int(size))
    if size > 40:
        size = int(round(size / 4) * 4)
    key = (kind, size, *a)
    if key not in _C:
        if len(_C) > 1500:
            _C.clear()
        _C[key] = globals()[kind](size, *a)
    return _C[key]


def spin(im, angle):
    if not angle:
        return im
    h, w = im.shape[:2]
    c, s = abs(math.cos(angle)), abs(math.sin(angle))
    W, H = (w, h) if abs(w - h) < 3 and w < 2000 and im[0, 0, 3] == 0 and im[-1, -1, 3] == 0 and im[0, -1, 3] == 0 else (int(w * c + h * s) + 2, int(w * s + h * c) + 2)
    M = cv2.getRotationMatrix2D((w / 2 - 0.5, h / 2 - 0.5), -math.degrees(angle), 1.0)
    M[:, 2] += ((W - w) / 2, (H - h) / 2)
    return cv2.warpAffine(im, M, (W, H), flags=cv2.INTER_LINEAR)
