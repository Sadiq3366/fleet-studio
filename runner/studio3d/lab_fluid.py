"""Liquids for the "lab" style: position based fluid (Macklin & Mueller 2013) between the same solid shapes as lab_sim.
viscosity 0 = water, 95 = cold honey (the speed of neighbours is mixed, more passes = thicker). Blender makes the skin."""
import math

import numpy as np
from numba import njit, prange

import lab_sim as LS


@njit(cache=True, fastmath=True)
def _cells(p, h, H):
    n = len(p)
    head, nxt = np.full(H, -1, np.int64), np.empty(n, np.int64)
    for i in range(n):
        k = ((int(math.floor(p[i, 0] / h)) * 73856093) ^ (int(math.floor(p[i, 1] / h)) * 19349663) ^ (int(math.floor(p[i, 2] / h)) * 83492791)) & (H - 1)
        nxt[i] = head[k]
        head[k] = i
    return head, nxt


@njit(cache=True, fastmath=True, parallel=True)
def _near(p, h, head, nxt, H, nb, cnt):
    M = nb.shape[1]
    for i in prange(len(p)):
        c = 0
        a, b, d = int(math.floor(p[i, 0] / h)), int(math.floor(p[i, 1] / h)), int(math.floor(p[i, 2] / h))
        for x in range(a - 1, a + 2):
            for y in range(b - 1, b + 2):
                for z in range(d - 1, d + 2):
                    j = head[((x * 73856093) ^ (y * 19349663) ^ (z * 83492791)) & (H - 1)]
                    while j >= 0:
                        if j != i and c < M and int(math.floor(p[j, 0] / h)) == x and int(math.floor(p[j, 1] / h)) == y and int(math.floor(p[j, 2] / h)) == z:
                            if (p[i, 0] - p[j, 0]) ** 2 + (p[i, 1] - p[j, 1]) ** 2 + (p[i, 2] - p[j, 2]) ** 2 < h * h:
                                nb[i, c] = j
                                c += 1
                        j = nxt[j]
        cnt[i] = c


@njit(cache=True, fastmath=True, parallel=True)
def _density(p, h, nb, cnt, rho0, lam, relax, stick):
    """lambda of every particle. stick = share of the pull that keeps the surface together"""
    a, b = 315 / (64 * math.pi * h ** 9), 45 / (math.pi * h ** 6)
    for i in prange(len(p)):
        rho, gx, gy, gz, s2 = a * h ** 6, 0.0, 0.0, 0.0, 0.0
        for c in range(cnt[i]):
            j = nb[i, c]
            dx, dy, dz = p[i, 0] - p[j, 0], p[i, 1] - p[j, 1], p[i, 2] - p[j, 2]
            r2 = dx * dx + dy * dy + dz * dz
            if r2 >= h * h:
                continue
            r = math.sqrt(r2) + 1e-9
            rho += a * (h * h - r2) ** 3
            g = -b * (h - r) ** 2 / r / rho0
            gx, gy, gz = gx + g * dx, gy + g * dy, gz + g * dz
            s2 += g * g * r2
        C = rho / rho0 - 1
        if C < 0:
            C *= stick
        lam[i] = -C / (s2 + gx * gx + gy * gy + gz * gz + relax)


@njit(cache=True, fastmath=True, parallel=True)
def _shift(p, h, nb, cnt, rho0, lam, out):
    b = 45 / (math.pi * h ** 6)
    q0 = (h * h - (.2 * h) ** 2) ** 3
    for i in prange(len(p)):
        x = y = z = 0.0
        for c in range(cnt[i]):
            j = nb[i, c]
            dx, dy, dz = p[i, 0] - p[j, 0], p[i, 1] - p[j, 1], p[i, 2] - p[j, 2]
            r2 = dx * dx + dy * dy + dz * dz
            if r2 >= h * h:
                continue
            r = math.sqrt(r2) + 1e-9
            t = ((h * h - r2) ** 3 / q0) ** 4                # keeps particles from clumping
            g = -b * (h - r) ** 2 / r / rho0 * (lam[i] + lam[j] - 2e-4 * h * h * t)
            x, y, z = x + g * dx, y + g * dy, z + g * dz
        m = math.sqrt(x * x + y * y + z * z) + 1e-12
        k = min(1.0, .12 * h / m)
        out[i, 0], out[i, 1], out[i, 2] = x * k, y * k, z * k


@njit(cache=True, fastmath=True, parallel=True)
def _thick(v, p, h, nb, cnt, k, out):
    for i in prange(len(p)):
        x = y = z = w = 0.0
        for c in range(cnt[i]):
            j = nb[i, c]
            r2 = (p[i, 0] - p[j, 0]) ** 2 + (p[i, 1] - p[j, 1]) ** 2 + (p[i, 2] - p[j, 2]) ** 2
            q = max(0.0, 1 - r2 / (h * h)) ** 2
            x, y, z, w = x + q * v[j, 0], y + q * v[j, 1], z + q * v[j, 2], w + q
        if w > 0:
            out[i, 0], out[i, 1], out[i, 2] = v[i, 0] + k * (x / w - v[i, 0]), v[i, 1] + k * (y / w - v[i, 1]), v[i, 2] + k * (z / w - v[i, 2])
        else:
            out[i] = v[i]


@njit(cache=True, fastmath=True, parallel=True)
def _cling(p, v, reach, k, pull, PK, PA, PP, PR, PV, PB):
    """a thick liquid sticks: next to stone it moves (almost) with the stone and is drawn to it"""
    for i in prange(len(p)):
        nn = np.empty(3)
        for j in range(len(PK)):
            c = LS._touch(PK[j], PA[j], PP[j], PR[j], PB[j], p[i, 0], p[i, 1], p[i, 2], reach, nn)
            if c > 0:
                for d in range(3):
                    v[i, d] += k * (PV[j, d] - v[i, d]) - pull * nn[d]
                break


def run(world, pts, d, visc, seconds, sub=6, iters=4, speed=(0, 0, 0)):
    """pts = start grid with spacing d. world = World with the solid shapes only -> F like World.run, plus F['fluid']"""
    h, n, fps = 2.1 * d, len(pts), world.fps
    dt = 1 / fps / sub
    x = np.array(pts, float)
    v = np.tile(np.array(speed, float), (n, 1))
    H = 1
    while H < 2 * n:
        H *= 2
    nb, cnt, lam = np.empty((n, 72), np.int64), np.zeros(n, np.int64), np.zeros(n)
    g = np.stack(np.meshgrid(*[np.arange(-3, 4) * d] * 3, indexing="ij"), -1).reshape(-1, 3)
    r2 = (g ** 2).sum(1)
    rho0 = float((315 / (64 * math.pi * h ** 9) * np.clip(h * h - r2, 0, None) ** 3).sum())
    b2 = 45 / (math.pi * h ** 6)
    r = np.sqrt(r2) + 1e-9
    relax = .02 * float(((b2 * np.clip(h - r, 0, None) ** 2 / rho0) ** 2).sum())
    passes, k = (0, 0) if visc <= 0 else (1 + int(visc / 100 * 24), min(.97, .10 + visc / 60))
    R, w, bounce = np.full(n, .5 * d), np.ones(n), np.zeros(n)
    tmp = np.empty((n, 3))
    F = dict(fluid=[], pos=[], rot=[], events=[], balls=[], hair=[], skins=[], rub=[])
    last, flow = -1.0, []
    mv = [i for i, q in enumerate(world.prims) if q["move"]]
    for f in range(int(seconds * fps)):
        P0, R0 = world.pose(f / fps)
        F["fluid"].append(x.astype(np.float32))
        F["pos"].append(P0)
        F["rot"].append(R0)
        hits = 0
        for s in range(sub):
            t = f / fps + s * dt
            Pb, Rb = world.pose(t)
            P, Q = world.pose(t + dt)
            V, W = (P - Pb) / dt, np.zeros_like(P)
            for i in mv:
                S = (Q[i] - Rb[i]) @ Rb[i].T / dt
                W[i] = S[2, 1], S[0, 2], S[1, 0]
            v[:, 2] -= world.g * dt * (x[:, 2] > -2.2)
            p = x + v * dt
            head, nxt = _cells(p, h, H)
            _near(p, h, head, nxt, H, nb, cnt)
            hv, hk, fix = np.zeros(n), np.full(n, -1, np.int64), np.zeros((n, 3))
            for _ in range(iters):
                _density(p, h, nb, cnt, rho0, lam, relax, .15 if visc > 0 else .06)
                _shift(p, h, nb, cnt, rho0, lam, tmp)
                p += tmp
                LS._solids(p, x, v, R, w, hv, hk, dt, world.K, world.A, P, Q, V, W, world.B, world.F, bounce, fix)
            v = (p - x) / dt
            q = np.linalg.norm(v, axis=1, keepdims=True)
            v *= np.minimum(1, 9 / (q + 1e-9))
            if visc > 0:
                _cling(p, v, 1.25 * d, 1 - math.exp(-dt * 55 * (visc / 100) ** 1.5), dt * 14 * min(1, visc / 40), world.K, world.A, P, Q, V, world.B)
            for _ in range(passes):
                _thick(v, p, h, nb, cnt, k, tmp)
                v[:] = tmp
            x = p
            hits += int((hv > .8).sum())
            if hits > n * .002 and t - last > .05:
                i = int(hv.argmax())
                F["events"].append((t, *x[i], min(6, hv[i]), -3, -1))
                last = t
        v[x[:, 2] < -2.2] = 0
        flow.append(hits / n)
    for a in ("fluid", "pos", "rot"):
        F[a] = np.array(F[a])
    F["events"] = np.array(F["events"], float).reshape(-1, 7)
    F["frames"], F["flow"] = len(F["pos"]), flow
    return F


def block(size, d, at):
    a = [np.arange(-s / 2 + d / 2, s / 2, d) for s in size]
    return np.stack(np.meshgrid(*a, indexing="ij"), -1).reshape(-1, 3) + np.asarray(at)
