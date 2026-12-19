"""Marble race physics in "track space" (pure numpy: runs the same on the host and inside Blender).

The track is a centre line with a rotation-minimising frame (T forward, U up out of the channel, S sideways).
A marble lives at (s along the track, a = angle around the half-pipe). Gravity, centrifugal force in turns and
loops, rolling resistance, air drag, boosters, bumper pegs and marble-marble collisions (resolved in 3D, then
projected back) give realistic racing: marbles ride up the walls in curves, overtake, bump and swap places.
Same seed -> exactly the same race on every computer (cloud chunks render the same race).
"""
import math

import numpy as np

G = np.array([0.0, 0.0, -9.81])
NAMES = ["Ruby", "Cobalt", "Lime", "Amber", "Violet", "Teal", "Rose", "Gold", "Onyx", "Pearl", "Coral", "Mint",
         "Indigo", "Saffron", "Jade", "Crimson", "Azure", "Peach", "Plum", "Ivory", "Copper", "Sky", "Lava", "Frost"]
COLORS = {"Ruby": (0.85, 0.03, 0.08), "Cobalt": (0.02, 0.12, 0.85), "Lime": (0.35, 0.9, 0.05), "Amber": (1.0, 0.55, 0.02),
          "Violet": (0.45, 0.08, 0.9), "Teal": (0.0, 0.65, 0.6), "Rose": (1.0, 0.3, 0.55), "Gold": (1.0, 0.78, 0.2),
          "Onyx": (0.03, 0.03, 0.035), "Pearl": (0.92, 0.9, 0.86), "Coral": (1.0, 0.38, 0.25), "Mint": (0.45, 1.0, 0.7),
          "Indigo": (0.18, 0.05, 0.6), "Saffron": (1.0, 0.7, 0.0), "Jade": (0.05, 0.55, 0.25), "Crimson": (0.6, 0.0, 0.05),
          "Azure": (0.1, 0.5, 1.0), "Peach": (1.0, 0.65, 0.45), "Plum": (0.45, 0.05, 0.35), "Ivory": (1.0, 0.97, 0.85),
          "Copper": (0.8, 0.35, 0.15), "Sky": (0.45, 0.8, 1.0), "Lava": (1.0, 0.18, 0.0), "Frost": (0.75, 0.9, 1.0)}


# ====================================================================== track centre line
class TrackBuilder:
    """Appends segments; keeps position, heading (yaw) and a step size. Produces dense points + segment tags."""

    def __init__(self, rng, step=0.08, start=(0.0, 0.0, 30.0)):
        self.rng = rng
        self.step = step
        self.p = np.array(start, float)
        self.yaw = float(rng.uniform(0, 2 * math.pi))
        self.pts = [self.p.copy()]
        self.tags = ["start"]
        self.features = []                      # (kind, s0, s1, extra)
        self.len = 0.0

    def _push(self, q, tag):
        d = float(np.linalg.norm(q - self.pts[-1]))
        self.len += d
        self.pts.append(q.copy())
        self.tags.append(tag)

    def _feature(self, kind, s0, **kw):
        self.features.append(dict(kind=kind, s0=s0, s1=self.len, **kw))

    def straight(self, L, slope_deg=-4.0, tag="straight"):
        s0 = self.len
        n = max(2, int(L / self.step))
        sl = math.radians(slope_deg)
        d = np.array([math.cos(self.yaw) * math.cos(sl), math.sin(self.yaw) * math.cos(sl), math.sin(sl)])
        for _ in range(n):
            self.p = self.p + d * (L / n)
            self._push(self.p, tag)
        self._feature(tag, s0)

    def turn(self, R, angle_deg, slope_deg=-4.0, tag="turn"):
        s0 = self.len
        ang = math.radians(angle_deg)
        L = abs(ang) * R
        n = max(4, int(L / self.step))
        sl = math.tan(math.radians(slope_deg))
        for _ in range(n):
            self.yaw += ang / n
            dl = L / n
            self.p = self.p + np.array([math.cos(self.yaw) * dl, math.sin(self.yaw) * dl, sl * dl])
            self._push(self.p, tag)
        self._feature(tag, s0, R=R, angle=angle_deg)

    def helix(self, R, turns, drop_per_turn=1.6, direction=1, tag="spiral"):
        self.turn(R, 360.0 * turns * direction, -math.degrees(math.atan(drop_per_turn / (2 * math.pi * R))), tag)

    def wave(self, L, amp=0.6, waves=2, base_slope=-4.0, tag="wave"):
        s0 = self.len
        n = max(8, int(L / self.step))
        sl = math.tan(math.radians(base_slope))
        z0 = self.p[2]
        x0 = self.p.copy()
        d = np.array([math.cos(self.yaw), math.sin(self.yaw), 0.0])
        for i in range(1, n + 1):
            u = i / n
            q = x0 + d * (L * u)
            q[2] = z0 + sl * L * u - amp * math.sin(math.pi * waves * u) ** 2
            self.p = q
            self._push(q, tag)
        self._feature(tag, s0)

    def loop(self, R, side=1, tag="loop"):
        s0 = self.len
        L = 2 * math.pi * R
        n = max(24, int(L / self.step))
        x0 = self.p.copy()
        f = np.array([math.cos(self.yaw), math.sin(self.yaw), 0.0])
        lat = np.array([-math.sin(self.yaw), math.cos(self.yaw), 0.0]) * side
        shift = 0.9                                         # sideways offset so the loop exit misses its entry
        for i in range(1, n + 1):
            ph = 2 * math.pi * i / n
            q = x0 + f * (R * math.sin(ph)) + np.array([0, 0, R * (1 - math.cos(ph))]) + lat * shift * (ph / (2 * math.pi))
            self.p = q
            self._push(q, tag)
        self._feature(tag, s0, R=R)
        self.straight(1.2, -2, "straight")

    def finish(self, L=8.0):
        s0 = self.len
        self.straight(L, -1.0, "finish")
        return s0


def rmf_frames(P):
    """tangents + rotation minimising frames (double reflection, Wang et al.) -> T, U, S."""
    d = np.diff(P, axis=0)
    T = np.vstack([d, d[-1:]])
    T /= np.linalg.norm(T, axis=1)[:, None]
    U = np.zeros_like(T)
    up = np.array([0.0, 0.0, 1.0])
    u0 = up - T[0] * (up @ T[0])
    U[0] = u0 / np.linalg.norm(u0)
    for i in range(len(P) - 1):
        v1 = P[i + 1] - P[i]
        c1 = v1 @ v1
        if c1 < 1e-12:
            U[i + 1] = U[i]
            continue
        rL = U[i] - (2 / c1) * (v1 @ U[i]) * v1
        tL = T[i] - (2 / c1) * (v1 @ T[i]) * v1
        v2 = T[i + 1] - tL
        c2 = v2 @ v2
        U[i + 1] = rL - (2 / c2) * (v2 @ rL) * v2 if c2 > 1e-12 else rL
        U[i + 1] /= np.linalg.norm(U[i + 1])
    S = np.cross(T, U)
    return T, U, S


def upright_frames(T, U, s, loops):
    """RMF frames slowly roll over on downhill spirals (the channel ends up upside down). Untwist them: the open side
    faces up everywhere, except inside loops, where the frame goes around and the correction is blended through."""
    up = np.array([0.0, 0.0, 1.0])
    W = up - T * (T @ up)[:, None]
    W /= np.linalg.norm(W, axis=1)[:, None] + 1e-9
    th = np.arctan2(np.einsum("ij,ij->i", np.cross(U, W), T), np.einsum("ij,ij->i", U, W))
    free = np.ones(len(s), bool)
    for a, b in loops:
        free &= ~((s >= a) & (s <= b))
    idx = np.nonzero(free)[0]
    th = np.interp(np.arange(len(s)), idx, np.unwrap(th[idx]))      # loops: smooth blend from entry to exit
    c, si = np.cos(th)[:, None], np.sin(th)[:, None]
    U2 = U * c + np.cross(T, U) * si
    U2 /= np.linalg.norm(U2, axis=1)[:, None]
    return U2, np.cross(T, U2)


class Track:
    def __init__(self, pts, tags, features, finish_s, Rc):
        P = np.asarray(pts, float)
        self.raw_pts, self.raw_tags = P, list(tags)
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
        self.s = np.concatenate([[0], np.cumsum(seg)])
        self.L = float(self.s[-1])
        # resample evenly (simpler lookups)
        n = int(self.L / 0.05) + 1
        su = np.linspace(0, self.L, n)
        self.P = np.stack([np.interp(su, self.s, P[:, k]) for k in range(3)], 1)
        tag_idx = np.searchsorted(self.s, su, side="right") - 1
        self.tags = [tags[min(i, len(tags) - 1)] for i in tag_idx]
        self.s = su
        self.ds = su[1] - su[0]
        self.T, self.U, self.S = rmf_frames(self.P)
        self.U, self.S = upright_frames(self.T, self.U, self.s,
                                        [(f["s0"] - 0.3, f["s1"] + 0.3) for f in features if f["kind"] == "loop"])
        K = np.gradient(self.T, self.ds, axis=0)
        self.K = K
        self.features = features
        self.finish_s = finish_s
        self.Rc = Rc

    def frame_at(self, s):
        i = np.clip((np.asarray(s) / self.ds).astype(int), 0, len(self.P) - 2)
        f = np.clip(np.asarray(s) / self.ds - i, 0, 1)[..., None]
        lerp = lambda A: A[i] * (1 - f) + A[i + 1] * f                                  # noqa: E731
        return lerp(self.P), lerp(self.T), lerp(self.U), lerp(self.S), lerp(self.K)


def build_track(rng, target_len, style):
    """random but rideable layout: start ramp, then a mix of turns, spirals, waves, drops, loops (after a booster)."""
    tb = TrackBuilder(rng)
    tb.straight(4.0, -14, "start")
    boosters, pegs = [], []
    kinds = ["turn", "turn", "spiral", "wave", "drop", "straight", "loop", "pegs", "spiral", "turn", "booster"]
    if not style.get("loops", True):
        kinds.remove("loop")
    last = None
    while tb.len < target_len:
        k = str(rng.choice(kinds))
        if k == last and k not in ("turn",):
            continue
        last = k
        if k == "turn":
            tb.turn(rng.uniform(2.2, 5.0), rng.choice([-1, 1]) * rng.uniform(70, 200), -rng.uniform(3, 6))
        elif k == "spiral":
            tb.helix(rng.uniform(1.8, 3.0), int(rng.integers(2, 4)), rng.uniform(1.3, 2.0), int(rng.choice([-1, 1])))
        elif k == "wave":
            tb.wave(rng.uniform(8, 14), rng.uniform(0.4, 0.8), int(rng.integers(1, 3)))
        elif k == "drop":
            tb.straight(rng.uniform(3, 5), -rng.uniform(20, 30), "drop")
            tb.straight(1.5, -3, "straight")
        elif k == "straight":
            tb.straight(rng.uniform(5, 9), -rng.uniform(3, 6), "bridge")
        elif k == "loop":
            s0 = tb.len
            tb.straight(3.0, -3, "booster")
            boosters.append((s0, tb.len, 7.6))
            tb.loop(rng.uniform(1.1, 1.5), int(rng.choice([-1, 1])))
        elif k == "pegs":
            s0 = tb.len
            tb.straight(rng.uniform(7, 10), -rng.uniform(5, 8), "pegs")
            n = int(rng.integers(5, 10))
            for j in range(n):
                pegs.append((s0 + 1.0 + j * (tb.len - s0 - 2) / n, float(rng.uniform(-0.6, 0.6))))
        elif k == "booster":
            s0 = tb.len
            tb.straight(3.0, -2, "booster")
            boosters.append((s0, tb.len, 6.0))
    finish_s = tb.finish(9.0)
    tr = Track(tb.pts, tb.tags, tb.features, finish_s, Rc=0.34)
    tr.boosters, tr.pegs = boosters, pegs
    return tr


# ====================================================================== race
class Race:
    def __init__(self, rng, track, n, r=0.07):
        self.rng, self.tr, self.n, self.r = rng, track, n, r
        self.rho = track.Rc - r
        self.amax = math.radians(78)
        # starting grid: rows across the channel
        per = 3
        self.s = np.array([2.6 - (i // per) * 2.4 * r for i in range(n)], float)
        self.a = np.array([(i % per - (per - 1) / 2) * 0.55 for i in range(n)], float) + rng.normal(0, 0.03, n)
        self.sd = rng.normal(0.0, 0.05, n)
        self.ad = np.zeros(n)
        self.k_roll = rng.uniform(0.06, 0.22, n)               # every marble a little different -> unpredictable
        self.c_air = rng.uniform(0.018, 0.034, n)
        self.form_w = rng.uniform(0.35, 0.8, n)                 # good and bad spells (rad/s): nobody is fastest all race
        self.form_p = rng.uniform(0, 2 * math.pi, n)
        self.stall = np.zeros(n)
        self.loops = [(f["s0"], f["s1"]) for f in track.features if f["kind"] == "loop"]
        self.finish_t = np.full(n, np.inf)
        self.place = np.zeros(n, int)
        self.order_done = 0
        self.events = []                                         # (t, kind, strength, marble, xyz)
        self.t = 0.0
        self.rot = np.tile(np.array([1.0, 0, 0, 0]), (n, 1))   # quaternion per marble (rolling)
        self.peg_pos = None
        if track.pegs:
            ps = np.array([p[0] for p in track.pegs])
            pa = np.array([p[1] for p in track.pegs])
            C, T, U, S, K = track.frame_at(ps)
            self.peg_pos = C + self.rho * (-U * np.cos(pa)[:, None] + S * np.sin(pa)[:, None])
        self.peg_r = 0.045

    def positions(self, s=None, a=None):
        s = self.s if s is None else s
        a = self.a if a is None else a
        C, T, U, S, K = self.tr.frame_at(s)
        return C + self.rho * (-U * np.cos(a)[:, None] + S * np.sin(a)[:, None]), T, U, S, K

    def step(self, dt):
        tr = self.tr
        X, T, U, S, K = self.positions()
        ca, sa = np.cos(self.a), np.sin(self.a)
        ea = U * sa[:, None] + S * ca[:, None]
        gT = T @ G
        sdd = (5 / 7) * gT - self.k_roll * np.tanh(self.sd * 4) - self.c_air * self.sd * np.abs(self.sd)
        add = (5 / 7) * ((ea @ G) - self.sd ** 2 * np.einsum("ij,ij->i", K, ea)) / self.rho - 2.2 * self.ad
        self._race_craft(sdd, add)
        # boosters: push towards the booster speed
        for b0, b1, vb in tr.boosters:
            m = (self.s > b0) & (self.s < b1 + 0.6) & (self.sd < vb)
            if m.any():
                sdd[m] += 14.0
                if self.rng.random() < 0.02:
                    self.events.append((self.t, "boost", 0.6, int(np.nonzero(m)[0][0]), X[m][0].tolist()))
        # loops: the track grips like a magnet rail - never slower than 4 m/s inside
        for l0, l1 in self.loops:
            m = (self.s > l0) & (self.s < l1) & (self.sd < 4.0)
            sdd[m] += 25.0
        # anti-stall: a marble stuck for 1.5 s gets a nudge (like a shaking track)
        self.stall = np.where(np.abs(self.sd) < 0.15, self.stall + dt, 0.0)
        sdd[self.stall > 1.5] += 6.0
        sdd += np.clip(1.4 - self.sd, 0.0, 1.4) * 4.5          # never crawl: dips and pegs slow a marble, not trap it
        # tiny track bumps -> nobody rides exactly the same line
        add += self.rng.normal(0, 1.2, self.n) * (np.abs(self.sd) > 0.5)
        # finished marbles brake and line up in finishing order
        done = np.isfinite(self.finish_t)
        if done.any():
            target = tr.L - 0.4 - self.place[done] * 2.3 * self.r
            sdd[done] = 3.0 * (target - self.s[done]) - 3.0 * self.sd[done]
            add[done] = -3.0 * self.a[done] - 3.0 * self.ad[done]
        self.sd += sdd * dt
        self.ad += add * dt
        self.s += self.sd * dt
        self.a += self.ad * dt
        self.s = np.clip(self.s, 0.05, tr.L - 0.05)
        # rim of the half-pipe
        hit = np.abs(self.a) > self.amax
        if hit.any():
            self.a[hit] = np.sign(self.a[hit]) * self.amax
            v = np.abs(self.ad[hit]) * self.rho
            self.ad[hit] *= -0.35
            for i in np.nonzero(hit & (np.abs(self.ad) * self.rho > 0.4))[0]:
                self.events.append((self.t, "rim", float(min(1, v.max() / 3)), int(i), X[i].tolist()))
        self._collide()
        self._pegs()
        self._roll(dt)
        # finish line
        cross = (~done) & (self.s >= tr.finish_s)
        for i in np.nonzero(cross)[0][np.argsort(-self.s[cross])] if cross.any() else []:
            self.order_done += 1
            self.place[i] = self.order_done - 1
            self.finish_t[i] = self.t
            self.events.append((self.t, "finish", 1.0 if self.order_done == 1 else 0.5, int(i), X[i].tolist()))
        self.t += dt

    def _race_craft(self, sdd, add):
        """what makes a race: slipstream behind another marble, headwind for the leader, changing form, and pulling
        out sideways to overtake instead of queueing in single file."""
        run = ~np.isfinite(self.finish_t)
        if run.sum() < 2:
            return
        s = np.where(run, self.s, -np.inf)
        lead = s.max()
        gap = np.where(run, lead - self.s, 0.0)
        sdd += np.where(run, 1.1 * np.tanh(gap / 1.6) + np.minimum(0.12 * gap, 1.6), 0.0)     # the pack sucks stragglers along
        sdd += np.where(run, 0.75 * np.sin(self.form_w * self.t + self.form_p), 0.0)
        ds = self.s[None, :] - self.s[:, None]                  # ds[i, j] > 0: j is ahead of i
        da = self.a[None, :] - self.a[:, None]
        ahead = (ds > 0.02) & run[None, :] & run[:, None]
        sdd[(ahead & (ds < 1.3)).any(1)] += 0.8                 # slipstream
        sdd[int(np.argmax(s))] -= 0.5                           # the leader breaks the wind
        block = ahead & (ds < 2.6 * self.r) & (np.abs(da) < 2.1 * self.r / self.rho)
        for i in np.nonzero(block.any(1))[0]:
            j = int(np.argmin(np.where(block[i], ds[i], np.inf)))
            side = -np.sign(da[i, j]) if abs(da[i, j]) > 0.03 else (1.0 if (i + j) % 2 else -1.0)
            add[i] += 17.0 * side                               # pull out and pass
            sdd[i] += 1.0

    def _vel3(self, T, ea):
        return T * self.sd[:, None] + ea * (self.rho * self.ad)[:, None]

    def _apply_dv(self, i, dv, T, ea):
        self.sd[i] += dv @ T[i]
        self.ad[i] += (dv @ ea[i]) / self.rho

    def _collide(self):
        X, T, U, S, K = self.positions()
        ca, sa = np.cos(self.a), np.sin(self.a)
        ea = U * sa[:, None] + S * ca[:, None]
        V = self._vel3(T, ea)
        D = X[:, None, :] - X[None, :, :]
        d2 = (D ** 2).sum(-1)
        ii, jj = np.nonzero(np.triu(d2 < (2 * self.r) ** 2, 1))
        for i, j in zip(ii, jj):
            d = math.sqrt(d2[i, j]) + 1e-9
            n = D[i, j] / d
            vrel = (V[i] - V[j]) @ n
            over = 2 * self.r - d
            # separate (in track space)
            for k, sg in ((i, 1), (j, -1)):
                dx = n * (sg * over * 0.5)
                self.s[k] += dx @ T[k]
                self.a[k] += (dx @ ea[k]) / self.rho
            if vrel < 0:
                J = -(1 + 0.85) * vrel / 2
                self._apply_dv(i, n * J, T, ea)
                self._apply_dv(j, -n * J, T, ea)
                if J > 0.15:
                    self.events.append((self.t, "clack", float(min(1, J / 1.5)), int(i), X[i].tolist()))

    def _pegs(self):
        if self.peg_pos is None:
            return
        X, T, U, S, K = self.positions()
        ca, sa = np.cos(self.a), np.sin(self.a)
        ea = U * sa[:, None] + S * ca[:, None]
        D = X[:, None, :] - self.peg_pos[None]
        d = np.linalg.norm(D, axis=-1)
        ii, kk = np.nonzero(d < self.r + self.peg_r)
        if not len(ii):
            return
        V = self._vel3(T, ea)
        for i, k in zip(ii, kk):
            n = D[i, k] / (d[i, k] + 1e-9)
            over = self.r + self.peg_r - d[i, k]
            dx = n * over
            self.s[i] += dx @ T[i]
            self.a[i] += (dx @ ea[i]) / self.rho
            side = 1.0 if (n @ ea[i]) >= 0 else -1.0             # roll around the peg, never stuck on it
            self.ad[i] += side * 0.8 / self.rho
            vn = V[i] @ n
            if vn < -0.2:
                self._apply_dv(i, -1.25 * vn * n, T, ea)
                self.events.append((self.t, "peg", float(min(1, -vn / 2.5)), int(i), X[i].tolist()))

    def _roll(self, dt):
        X, T, U, S, K = self.positions()
        ca, sa = np.cos(self.a), np.sin(self.a)
        ea = U * sa[:, None] + S * ca[:, None]
        V = self._vel3(T, ea)
        nrm = U * ca[:, None] - S * sa[:, None]            # from contact point towards the channel axis
        w = np.cross(nrm, V) / self.r                       # rolling without slipping
        ang = np.linalg.norm(w, axis=1) * dt
        ax = w / (np.linalg.norm(w, axis=1)[:, None] + 1e-12)
        h = ang / 2
        dq = np.concatenate([np.cos(h)[:, None], ax * np.sin(h)[:, None]], 1)
        q = self.rot
        w1, x1, y1, z1 = dq.T
        w2, x2, y2, z2 = q.T
        self.rot = np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                             w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], 1)
        self.rot /= np.linalg.norm(self.rot, axis=1)[:, None]


def simulate(seed, n_marbles, target_seconds, fps, style=None):
    """-> dict with per-frame positions, rotations, standings + events. Deterministic for a seed."""
    rng = np.random.default_rng(seed)
    style = style or {}
    tr = build_track(rng, target_len=target_seconds * 5.8, style=style)
    race = Race(rng, tr, n_marbles)
    sub = 8
    dt = 1.0 / (fps * sub)
    pos, rot, order, prog, svals = [], [], [], [], []
    max_frames = int((target_seconds * 2.2 + 20) * fps)
    hold = int(round(style.get("hold", 2.5) * fps))            # marbles wait at the start gate (countdown)
    end_frame = None
    f = 0
    while f < max_frames:
        if f >= hold:
            for _ in range(sub):
                race.step(dt)
        X, *_ = race.positions()
        pos.append(X.copy())
        rot.append(race.rot.copy())
        key = np.where(np.isfinite(race.finish_t), -1e6 + race.finish_t, -race.s)
        order.append(np.argsort(key, kind="stable"))
        prog.append(race.s / tr.finish_s)
        svals.append(race.s.copy())
        f += 1
        nfin = int(np.isfinite(race.finish_t).sum())
        if end_frame is None and (nfin == n_marbles or nfin >= min(3, n_marbles)):
            end_frame = f + int((3.5 if nfin == n_marbles else 4.5) * fps)
        if end_frame is not None and f >= end_frame:
            break
    ev = [[float(t + hold / fps), k, float(g), int(i), [float(v) for v in x]] for (t, k, g, i, x) in race.events]
    return {"track": tr, "race": race, "pos": np.array(pos), "rot": np.array(rot), "order": np.array(order),
            "progress": np.array(prog), "s": np.array(svals), "events": ev, "frames": len(pos), "fps": fps,
            "hold": hold, "finish_t": race.finish_t + hold / fps}


# ====================================================================== shared by host + Blender
THEMES = {
    "garden": dict(label="Wooden Garden Run", track="wood", env="garden", marbles=("swirl", "glossy")),
    "neon": dict(label="Neon Night Run", track="neon", env="neon", marbles=("glossy", "swirl")),
    "crystal": dict(label="Crystal Studio Run", track="glass", env="studio", hue=0.5, marbles=("swirl", "glossy")),
    "candy": dict(label="Candy Land Run", track="candy", env="pastel", marbles=("glossy", "swirl")),
    "chrome": dict(label="Chrome Tower Run", track="chrome", env="studio", hue=0.74, marbles=("glossy", "swirl")),
    "desert": dict(label="Desert Canyon Run", track="stone", env="desert", marbles=("swirl", "glossy")),
    "midnight": dict(label="Midnight Gold Run", track="gold", env="dark", marbles=("glossy", "swirl")),
    "ice": dict(label="Frozen Ice Run", track="ice", env="snow", marbles=("glossy", "swirl")),
    "toy": dict(label="Toy Factory Run", track="toy", env="studio", hue=0.6, marbles=("glossy", "swirl")),
    "volcano": dict(label="Volcano Run", track="basalt", env="lava", marbles=("glossy", "swirl")),
    "moon": dict(label="Moon Base Run", track="white", env="moon", marbles=("glossy", "swirl")),
    "ocean": dict(label="Ocean Pier Run", track="driftwood", env="ocean", marbles=("glossy", "swirl")),
}


def distinct_names(rng, n):
    """marbles that can't be confused: every next one is among the most different colours left."""
    def seen(c):                                              # rough perceptual space: light, red-green, yellow-blue
        r, g, b = c
        return np.array([0.7 * (0.3 * r + 0.59 * g + 0.11 * b), 1.0 * (r - g), 0.8 * (0.5 * (r + g) - b)])
    P = {k: seen(COLORS[k]) for k in NAMES}
    out = [str(rng.choice(NAMES))]
    while len(out) < n:
        left = sorted((k for k in NAMES if k not in out), key=lambda k: -min(np.linalg.norm(P[k] - P[o]) for o in out))
        out.append(str(rng.choice(left[:2])))
    return [str(x) for x in rng.permutation(out)]


def excitement(sim):
    """how good a race is to watch: lead changes that last, different leaders, a winner who had to fight for it."""
    o, h, fps = sim["order"], sim["hold"], sim["fps"]
    fin = np.sort(sim["finish_t"])
    w = int(np.argmin(sim["finish_t"]))
    end = max(h + 10, int(fin[0] * fps))
    held, cur, n = [], None, 0
    for x in o[h:end, 0]:
        cur, n = (cur, n + 1) if x == cur else (x, 1)
        if n == int(0.6 * fps) and (not held or held[-1] != x):
            held.append(x)
    rank = lambda f: int(np.nonzero(o[min(len(o) - 1, int(h + (end - h) * f))] == w)[0][0]) + 1      # noqa: E731
    gap = float(fin[1] - fin[0]) if len(fin) > 1 else 0.0
    r = {"changes": max(0, len(held) - 1), "leaders": len(set(held)), "rank30": rank(0.3), "rank60": rank(0.6), "gap": gap,
         "missing": int(np.isinf(fin).sum())}
    r["score"] = (min(r["changes"], 8) + 1.5 * min(r["leaders"], 5) + 2 * (r["rank30"] > 1) + 3 * (r["rank60"] > 1) -
                  3 * (gap > 0.8) - 2 * (gap < 0.015) - 2 * max(0, r["missing"] - 1))
    r["good"] = (r["changes"] >= 4 and r["leaders"] >= 3 and r["rank30"] > 1 and r["rank60"] > 1 and 0.015 <= gap <= 0.8
                 and r["missing"] <= 1)
    return r


def params(seed, opts):
    """every random choice of a race that the host and Blender must agree on."""
    rng = np.random.default_rng([seed, 7])
    theme = opts.get("theme") if opts.get("theme") in THEMES else str(rng.choice(list(THEMES)))
    n = int(opts.get("count") or rng.integers(7, 11))
    n = max(2, min(n, len(NAMES)))
    names = distinct_names(rng, n)
    return {"theme": theme, "n": n, "names": names, "seconds": float(opts.get("seconds") or rng.uniform(46, 62)),
            "speed": float(opts.get("speed") or 1.0), "loops": bool(opts.get("loops", True))}


def run(seed, opts, fps):
    p = params(seed, opts)
    sim = simulate(seed, p["n"], p["seconds"] / p["speed"], fps, {"loops": p["loops"]})
    sim["params"] = p
    return sim


def save(sim, path):
    """npz + json (no pickle: host and Blender may run different numpy versions)."""
    import json
    tr, race = sim["track"], sim["race"]
    meta = {"tags": tr.raw_tags, "features": tr.features, "finish_s": tr.finish_s, "Rc": tr.Rc,
            "boosters": tr.boosters, "pegs": tr.pegs, "events": sim["events"], "frames": sim["frames"],
            "fps": sim["fps"], "hold": sim["hold"], "r": race.r, "rho": race.rho, "peg_r": race.peg_r,
            "params": sim.get("params", {})}
    np.savez_compressed(path, raw=tr.raw_pts, pos=sim["pos"].astype(np.float32), rot=sim["rot"].astype(np.float32),
                        order=sim["order"].astype(np.int16), s=sim["s"].astype(np.float32),
                        finish_t=sim["finish_t"], peg_pos=race.peg_pos if race.peg_pos is not None else np.zeros((0, 3)),
                        meta=np.frombuffer(json.dumps(meta).encode(), np.uint8))


class _Race:
    pass


def load(path):
    import json
    z = np.load(path)
    meta = json.loads(bytes(z["meta"]).decode())
    tr = Track(z["raw"], meta["tags"], meta["features"], meta["finish_s"], meta["Rc"])
    tr.boosters = [tuple(b) for b in meta["boosters"]]
    tr.pegs = [tuple(p) for p in meta["pegs"]]
    race = _Race()
    race.r, race.rho, race.peg_r = meta["r"], meta["rho"], meta["peg_r"]
    race.peg_pos = z["peg_pos"] if len(z["peg_pos"]) else None
    return {"track": tr, "race": race, "pos": z["pos"].astype(float), "rot": z["rot"].astype(float),
            "order": z["order"].astype(int), "s": z["s"].astype(float), "finish_t": z["finish_t"],
            "events": meta["events"], "frames": meta["frames"], "fps": meta["fps"], "hold": meta["hold"],
            "params": meta["params"]}
