"""Smooth meshes + inside tests for the bodies of the "lab" style (all at the origin)."""
import math

import numpy as np


def _grid(U, V, wrap=True):
    f = []
    for i in range(U - 1):
        for j in range(V if wrap else V - 1):
            k = (j + 1) % V
            f.append((i * V + j, i * V + k, (i + 1) * V + k, (i + 1) * V + j))
    return f


def ball(R, n=48):
    return capsule(R, 0.0, n)


def capsule(R, H, n=40):
    """standing capsule, H = half length of the straight part"""
    th = np.linspace(-math.pi / 2, math.pi / 2, n | 1)[1:-1]
    mid = len(th) // 2
    prof = [(R * math.cos(t), R * math.sin(t) + (-H if i <= mid else H)) for i, t in enumerate(th)]
    if H > 0:
        k = max(2, int(2 * H / (R * math.pi / n)))
        prof = prof[:mid + 1] + [(R, -H + 2 * H * j / k) for j in range(1, k + 1)] + prof[mid + 1:]
    m = 2 * n
    ph = np.arange(m) * 2 * math.pi / m
    V = np.array([(r * np.cos(a), r * np.sin(a), z) for r, z in prof for a in ph])
    F = _grid(len(prof), m)
    b = len(V)
    V = np.vstack([V, [[0, 0, -R - H], [0, 0, R + H]]])
    F += [(b, (j + 1) % m, j) for j in range(m)] + [(b + 1, b - m + j, b - m + (j + 1) % m) for j in range(m)]
    q = V.copy()
    q[:, 2] -= np.clip(q[:, 2], -H, H)

    def inside(P, d):
        z = P[:, 2] - np.clip(P[:, 2], -H, H)
        return np.sqrt(P[:, 0] ** 2 + P[:, 1] ** 2 + z ** 2) <= R - d + 1e-9
    return dict(v=V, f=F, n=q / np.linalg.norm(q, axis=1, keepdims=True), inside=inside, size=(R, R, R + H))


def ring(R, r, n=72):
    m = max(20, int(n * r / R * 1.4))
    a, b = np.meshgrid(np.arange(n) * 2 * math.pi / n, np.arange(m) * 2 * math.pi / m, indexing="ij")
    N = np.stack([np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)], -1).reshape(-1, 3)
    C = np.stack([R * np.cos(a), R * np.sin(a), 0 * a], -1).reshape(-1, 3)
    F = [(i * m + j, ((i + 1) % n) * m + j, ((i + 1) % n) * m + (j + 1) % m, i * m + (j + 1) % m) for i in range(n) for j in range(m)]

    def inside(P, d):
        return np.hypot(np.hypot(P[:, 0], P[:, 1]) - R, P[:, 2]) <= r - d + 1e-9
    return dict(v=C + r * N, f=F, n=N, inside=inside, size=(R + r, R + r, r), local=1.7 * r)


def block(hx, hy, hz, rd=0.04, n=14):
    """box with round edges, a cube sphere pushed out"""
    h = np.array([hx, hy, hz], float)
    V, N, F, key = [], [], [], {}
    k = [max(4, int(n * s / max(h))) for s in h]

    def ticks(s, c):
        e = np.array([0.0, .3, .7, 1.0]) * rd
        return np.unique(np.round(np.concatenate([-s + e, np.linspace(-s + rd, s - rd, c), s - e]), 6))
    T = [ticks(h[i], k[i]) for i in range(3)]
    for ax in range(3):
        u, w = (ax + 1) % 3, (ax + 2) % 3
        for sg in (-1, 1):
            I = np.empty((len(T[u]), len(T[w])), int)
            for i, a in enumerate(T[u]):
                for j, b in enumerate(T[w]):
                    p = np.empty(3)
                    p[ax], p[u], p[w] = sg * h[ax], a, b
                    kk = tuple(np.round(p, 5))
                    if kk not in key:
                        c = np.clip(p, -(h - rd), h - rd)
                        d = (p - c) / np.linalg.norm(p - c)
                        key[kk] = len(V)
                        V.append(c + rd * d)
                        N.append(d)
                    I[i, j] = key[kk]
            for i in range(len(T[u]) - 1):
                for j in range(len(T[w]) - 1):
                    q = (I[i, j], I[i + 1, j], I[i + 1, j + 1], I[i, j + 1])
                    F.append(q if sg > 0 else q[::-1])

    def inside(P, d):
        return (np.abs(P) <= h - d + 1e-9).all(1)
    return dict(v=np.array(V), f=F, n=np.array(N), inside=inside, size=tuple(h))


def spots(shape, n, seed=1, keep=None):
    """n even points on a mesh (area weighted, golden spread) with normals"""
    rng = np.random.default_rng(seed)
    V, N = shape["v"], shape["n"]
    T = np.array([t for f in shape["f"] for t in ([f[:3]] if len(f) == 3 else [(f[0], f[1], f[2]), (f[0], f[2], f[3])])])
    A = np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1)
    m = n * (6 if n < 3000 else 1)
    t = np.searchsorted(np.cumsum(A) / A.sum(), (np.arange(m) + rng.random(m)) / m).clip(0, len(T) - 1)
    a, b = np.sqrt(rng.random(m)), rng.random(m)
    w = np.stack([1 - a, a * (1 - b), a * b], 1)
    P = np.einsum("nk,nkd->nd", w, V[T[t]])
    Q = np.einsum("nk,nkd->nd", w, N[T[t]])
    if m > n:                                               # farthest points first: few hairs still look even
        pick, d = [0], np.linalg.norm(P - P[0], axis=1)
        for _ in range(n - 1):
            i = int(d.argmax())
            pick.append(i)
            d = np.minimum(d, np.linalg.norm(P - P[i], axis=1))
        P, Q = P[pick], Q[pick]
    return P, Q / np.linalg.norm(Q, axis=1, keepdims=True)


def star(R, h, points=5, deep=.42, n=100, rd=.05):
    """a thick star with round corners, standing on its points when turned by 90 degrees. h = half thickness"""
    a = np.arange(n) * 2 * math.pi / n

    def rad(t):
        return R * (1 - deep * (.5 - .5 * np.cos(points * t)) ** .8)
    r = rad(a)
    B = np.stack([r * np.cos(a), r * np.sin(a)], 1)
    T = np.roll(B, -1, 0) - np.roll(B, 1, 0)
    N2 = np.stack([T[:, 1], -T[:, 0]], 1) / np.linalg.norm(T, axis=1, keepdims=True)
    V, N, rows = [], [], []
    e = np.radians([0, 30, 60, 90])
    prof = [(-rd * (1 - math.sin(q)) if False else -rd + rd * math.cos(q), -h + rd - rd * math.sin(q), math.cos(q), -math.sin(q)) for q in e[::-1]]
    prof += [(0, z, 1, 0) for z in np.linspace(-h + rd, h - rd, 5)[1:-1]] + [(-rd + rd * math.cos(q), h - rd + rd * math.sin(q), math.cos(q), math.sin(q)) for q in e]
    for s in (.35, .7):                                      # the flat sides: rings towards the middle
        rows.append((s, -h, -1))
    P = [np.hstack([B * s, np.full((n, 1), z)]) for s, z, _ in rows]
    M = [np.tile((0, 0, -1.0), (n, 1)) for _ in rows]
    for off, z, c, s in prof:
        P.append(np.hstack([B + N2 * off, np.full((n, 1), z)]))
        M.append(np.hstack([N2 * c, np.full((n, 1), s)]))
    for s in (.7, .35):
        P.append(np.hstack([B * s, np.full((n, 1), h)]))
        M.append(np.tile((0, 0, 1.0), (n, 1)))
    V, N = np.vstack(P), np.vstack(M)
    F = _grid(len(P), n)
    F = [f[::-1] for f in F]
    k = len(V)
    V = np.vstack([V, [[0, 0, -h], [0, 0, h]]])
    N = np.vstack([N, [[0, 0, -1], [0, 0, 1]]])
    F += [(k, (j + 1) % n, j) for j in range(n)] + [(k + 1, k - n + j, k - n + (j + 1) % n) for j in range(n)]

    def out(f):                                              # does this face look outwards?
        c = np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]])
        return c @ N[list(f)].mean(0) >= 0
    F = [f if out(f) else f[::-1] for f in F]

    def inside(P, d):
        t = np.arctan2(P[:, 1], P[:, 0])
        return (np.hypot(P[:, 0], P[:, 1]) <= rad(t) - 1.25 * d) & (np.abs(P[:, 2]) <= h - d + 1e-9)
    return dict(v=V, f=F, n=N / np.linalg.norm(N, axis=1, keepdims=True), inside=inside, size=(R, R, h), local=.6 * R)
