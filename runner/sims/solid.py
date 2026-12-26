"""A challenge scene as plain data for the 3D studio (studio3d/bl/arena.py): every picture as lists of balls, blocks, rods, discs and coins.
The simulation runs once here; all render machines draw the same record."""
import json
import math

import cv2
import numpy as np

import games2
import quiz
import scenes2
from scenes2 import ease
from swarm import FPS, GX, GY

KINDS = dict(ball=6, tile=8, rod=9, disc=7, coin=10)         # numbers per row; the last three are always the colour


def _build(s, i, F):
    R, k, age = s.R, min(i, s.n1 - 1), s.reveal(i)
    n = s.counts[k]
    if age < .55:
        C = s.col[R.ids[k]] if s.back else s.col[:n]
        C = np.asarray(C, float)
        C = C + np.maximum(0, 95 - C.max(1))[:, None] * .8    # dark balls must be seen on the dark board
        r = R.r if s.back else R.r + (max(R.r, 17.0) - R.r) * max(0.0, 1 - n / 260)
        F["ball"].append(np.column_stack([R.pos[k], np.full(len(C), r), C]))
    if age < 0:
        q = R.segs[k]
        if len(q) and q[0][1] > -1500:
            F["rod"].append(np.column_stack([q[:, :5], np.full(len(q), 0 if s.solid else 1), np.tile(np.asarray(s.beam, float), (len(q), 1))]))
    return ease(age / .5) if age >= 0 else 0.0


def _break(s, i, F):
    q, k, S, age = s.q, min(i, s.shown - 1), s.q["size"], (i - s.shown) / FPS
    g = q["gone"]
    if age < 0:
        a = np.argwhere((g > i) & (g < 10 ** 9))
        F["tile"].append(np.column_stack([(a[:, 1] + .5) * S - GX, (a[:, 0] + .5) * S - GY, np.zeros(len(a)), np.full(len(a), S), np.zeros(len(a)), s.tiles[a[:, 0], a[:, 1]]]))
    a = np.argwhere((g <= i) & (g > i - 34))
    if len(a):                                               # a broken block jumps towards the camera and falls
        u = (i - g[a[:, 0], a[:, 1]]) / 34
        w = a[:, 1] * 9.0 + a[:, 0]
        F["tile"].append(np.column_stack([(a[:, 1] + .5) * S - GX + np.sin(w) * 60 * u, (a[:, 0] + .5) * S - GY + 330 * u * u - 90 * u, 190 * u, S * .8 * (1 - u) ** .5, w + u * 7,
                                          s.tiles[a[:, 0], a[:, 1]]]))
    if age < .3:
        hot = s.job["machine"] in ("ghost", "rockets")
        x = q["pos"][k]
        F["ball"].append(np.column_stack([x, np.broadcast_to(q["rad"][k], len(x)), np.tile((255, 190, 30) if hot else (250, 250, 255), (len(x), 1))]))
    for f, x, y, R in q["waves"]:
        u = (i - f) / 20
        if 0 <= u < 1:
            _ring(F, x, y, R * ease(u), 6 * (1 - u) + 1, (255, 190, 90))
    return 0.0


def _ring(F, x, y, R, w, c, a0=0.0, a1=2 * math.pi, n=48, glow=1):
    a = np.linspace(a0, a1, n)
    p = np.stack([x + np.cos(a) * R, y + np.sin(a) * R], 1)
    F["rod"].append(np.column_stack([p[:-1], p[1:], np.full(n - 1, w), np.full(n - 1, glow), np.tile(np.asarray(c, float), (n - 1, 1))]))


def _survive(s, i, F):
    q, k, age, A, r = s.q, min(i, s.shown - 1), (i - s.shown) / FPS, s.A, s.q["r"]
    X, ang, lives, alive, safe = q["F"][k]
    e = q["extra"][k]
    if "lava" in e:                                          # a glowing sea, made of rods from wall to wall
        for z, y in enumerate(np.arange(e["lava"] + 14, A.y1 - 6, 26)):
            a, b = A.width(min(y, A.y1 - 8))
            w = 5 * math.sin(k / 9 + z)
            F["rod"].append([[a + 16, y + w, b - 16, y - w, 17, 1, 170 if z else 255, 26 if z else 140, 4 if z else 20]])
    for x, y, z in e.get("holes", ()):
        F["disc"].append([[x, y, 80 * z, 1, 110, 40, 220], [x, y, 64 * z, 2, 40, 10, 90], [x, y, 52 * z, 3, 0, 0, 0]])
    if "R" in e:
        F["disc"].append([[0, 0, e["R"], 2, 26, 29, 38]])
        _ring(F, 0, 0, e["R"], 7, (255, 40, 40))
    if "gap" in e:
        g, w = e["gap"]
        _ring(F, 0, 0, A.R + 8, 12, s.edge, g + w, g - w + 2 * math.pi, 90, 0)
    if "segs" in e and age < 0:
        t = e["segs"]
        F["rod"].append(np.column_stack([t[:, :5], np.full(len(t), 1 if s.kind == "laser" else 0), np.tile((255., 40., 40.), (len(t), 1))]))
    w = q["winner"]
    for j in range(len(X)):
        if age >= 0 and j != w:
            continue
        hurt = safe[j] > .25 and s.lives > 1 and k // 6 % 2
        x, z, d, a = X[j], 0.0, 2 * r, ang[j]
        if not alive[j]:
            u = (i - q["out_at"][j]) / 50
            if u >= 1:
                continue
            p = q["F"][max(0, q["out_at"][j] - 1)][0][j]
            m = p / (np.hypot(*p) + 1e-6) if s.kind in ("gap", "shrink") else np.array([0, 1.2])
            x, z, d, a = p + m * 170 * u, 260 * u, d * (1 - .9 * u), a + 6 * u
        if age >= 0:
            v = ease(age / .5)
            x, z, d, a = x * (1 - v) + A.mid * v, 60 * v, d * (1 + 2.7 * v), a * (1 - v)
        F["coin"].append([[j, x[0], x[1], z, d, a, 0, *((255, 30, 30) if hurt else (245, 245, 250))]])
        if e.get("bomb", (-1,))[0] == j and age < 0:
            F["coin"].append([[len(s.codes), x[0], x[1] - r - 26, 40, 66 + 10 * math.sin(k / 4), 0, 1, 255, 60, 40]])
    if age >= 0:
        v = ease(age / .5)
        F["coin"].append([[len(s.codes) + 1, A.mid[0], A.mid[1] - r * 4.5 * v, 75, 190 * v + 1, 0, 1, 255, 220, 60]])
    return 0.0


def _war(s, i, F):
    q, k, age, S = s.q, min(i, s.shown - 1), (i - s.shown) / FPS, s.q["size"]
    own, X, team, r, share = q["F"][k]
    a = np.argwhere((own >= 0) & (own < len(s.codes)))
    o = own[a[:, 0], a[:, 1]]
    C = s.cols[o] * (1 - .12 * ((a[:, 0] + a[:, 1]) % 2))[:, None]
    lift = np.zeros(len(a))
    if age >= 0:
        v = ease(age / .5)
        C = np.where((o == q["winner"])[:, None], C, C * (1 - .7 * v))
        lift = np.where(o == q["winner"], 26 * v, 0)
    F["tile"].append(np.column_stack([(a[:, 1] + .5) * S - GX, (a[:, 0] + .5) * S - GY, lift, np.full(len(a), S), np.zeros(len(a)), C]))
    for f, x, y, t in q["waves"]:
        u = (i - f) / 24
        if 0 <= u < 1:
            _ring(F, x, y, 150 * ease(u) + 1, 8 * (1 - u) + 1, (255, 255, 255))
    if age < 0:
        for p, t, d in zip(X, team, r):
            if t >= 0:
                F["coin"].append([[t, p[0], p[1], 34, max(2.4 * d, 50), 0, 0, *s.cols[t]]])
    else:
        v = ease(age / .5)
        F["coin"].append([[q["winner"], *s.A.mid, 70, 300 * v + 1, 0, 0, *s.cols[q["winner"]]], [len(s.codes) + 1, s.A.mid[0], s.A.mid[1] - 215 * v, 90, 170 * v + 1, 0, 1, 255, 220, 60]])
    return 0.0


def stages(s, step, rng):
    """three moments of one level for the thumbnail: [(picture, words)]"""
    end = s.shown + 45
    if isinstance(s, scenes2.Build):
        part = np.array(s.counts[:s.shown], float) / s.total
    elif isinstance(s, games2.Break):
        part = np.searchsorted(s.order, np.arange(s.shown), side="right") / len(s.order)
    elif isinstance(s, games2.Survive):
        n = np.array([f[3].sum() for f in s.q["F"]])
        m = int(rng.integers(max(2, n[0] // 3), max(3, n[0] // 2) + 1))
        k = next(i for i, v in enumerate(n) if v <= m) + 24
        return [(30 // step, f"{n[0]} LEFT"), (min(k, s.shown - 1) // step, f"{n[min(k, s.shown - 1)]} LEFT"), (end // step, "1 LEFT")]
    else:
        return [(int(s.shown * u) // step, f"{round((1 - u) * s.shown / FPS)} SEC") for u in (.04, .55)] + [(end // step, "WINNER")]
    part = np.maximum.accumulate(part)
    mid = rng.uniform(.38, .62)
    F = [int(np.nonzero(part < .005)[0][-1]) if (part < .005).any() else 0, int(np.searchsorted(part, mid)), int(np.searchsorted(part, .985))]
    F = [min(f, s.shown - 1) for f in F]
    return [(f // step, f"{min(99, round(100 * part[f]))}%") for f in F]


def export(s, stem, step=2):
    """scene -> stem.npz + stem.json (+ pictures). Every second picture: 30 a second"""
    fn = {scenes2.Build: _build, games2.Break: _break, games2.Survive: _survive, games2.War: _war}[type(s)]
    rows, at, pic = {k: [] for k in KINDS}, {k: [0] for k in KINDS}, []
    frames = list(range(0, s.length, step))
    for i in frames:
        F = {k: [] for k in KINDS}
        pic.append(fn(s, i, F))
        for k, w in KINDS.items():
            q = np.vstack([np.asarray(x, float).reshape(-1, w) for x in F[k]]) if F[k] else np.zeros((0, w))
            rows[k].append(q.astype(np.float32))
            at[k].append(at[k][-1] + len(q))
    D = dict(pic=np.array(pic, np.float32))
    for k in KINDS:
        q = np.vstack(rows[k])
        D[k + "_c"] = np.clip(q[:, -3:], 0, 255).astype(np.uint8)
        D[k] = np.round(q[:, :-3] * 16).clip(-32000, 32000).astype(np.int16)
        D[k + "_at"] = np.array(at[k], np.int64)
    np.savez_compressed(stem + ".npz", **D)
    tex = []
    if isinstance(s, (games2.Survive, games2.War)):
        for n, c in enumerate(list(s.codes) + ["1f4a3", "1f451"]):
            im = quiz.icon(c, 256)
            t = np.zeros((256, 256, 4), np.uint8)
            h, w = im.shape[:2]
            t[(256 - h) // 2:(256 - h) // 2 + h, (256 - w) // 2:(256 - w) // 2 + w] = im
            cv2.imwrite(f"{stem}_t{n}.png", cv2.cvtColor(t, cv2.COLOR_RGBA2BGRA))
            tex.append(f"_t{n}.png")
    else:
        cv2.imwrite(stem + "_pic.png", cv2.cvtColor(s.picture(1), cv2.COLOR_RGB2BGR))
    edge = getattr(s, "edge", None)
    if edge is None:
        edge = np.array((250, 200, 60) if isinstance(s, games2.Break) else (240, 240, 245))
    if isinstance(s, games2.Survive) and s.kind == "walls":
        edge = np.array((255, 40, 40))
    A = s.A
    json.dump(dict(frames=len(frames), step=step, tex=tex, pic="_pic.png" if not tex else None, behind=isinstance(s, games2.Break), wall=np.round(A.pts, 2).tolist(), box=[float(A.x0), float(A.y0), float(A.x1), float(A.y1)],
                   edge=[int(v) for v in edge], open=isinstance(s, games2.Survive) and s.kind == "gap", danger=isinstance(s, games2.Survive) and s.kind == "shrink"), open(stem + ".json", "w"))
    return len(frames)
