"""Three more kinds of challenge videos (see scenes2.Build for the first two).

  BREAK    a wall of blocks hides a picture; balls smash the blocks, guess what is behind them
  SURVIVE  characters fight in an arena, the last one wins; pick yours
  WAR      every character paints the ground; who owns the most at the end?
Each simulation runs once and remembers everything; drawing only reads it."""
import math

import cv2
import numpy as np
from numba import njit

import board as B
import build
import quiz
from scenes2 import HOLD, Scene, ease
from swarm import FPS, GX, GY, Arena, Swarm, _sd


# ================================================================ BREAK
@njit(cache=True)
def _smash(x, v, r, n, tile, S, wall, g, keep, dt, out, ghost):
    """balls against blocks (tile > 0) and the wall. out: broken block, ball. ghost = blocks a ball flies through before it bounces"""
    h, k, ny, nx = dt / 8, 0, tile.shape[0], tile.shape[1]
    for s in range(8):
        for i in range(n):
            v[i, 0] += g[0] * h
            v[i, 1] += g[1] * h
            sp = math.sqrt(v[i, 0] ** 2 + v[i, 1] ** 2) + 1e-9
            if keep > 0:                                     # the balls never get tired
                f = 1 + (keep / sp - 1) * .02
                v[i, 0] *= f
                v[i, 1] *= f
            x[i, 0] += v[i, 0] * h
            x[i, 1] += v[i, 1] * h
            d, a, b = _sd(wall, x[i, 0], x[i, 1])
            if d < r[i]:
                x[i, 0] += a * (r[i] - d)
                x[i, 1] += b * (r[i] - d)
                vn = v[i, 0] * a + v[i, 1] * b
                if vn < 0:
                    v[i, 0] -= 2 * vn * a
                    v[i, 1] -= 2 * vn * b
            c0, c1 = int((x[i, 0] - r[i] + GX) / S), int((x[i, 0] + r[i] + GX) / S)
            r0, r1 = int((x[i, 1] - r[i] + GY) / S), int((x[i, 1] + r[i] + GY) / S)
            nxs = nys = 0.0
            for q in range(max(0, r0), min(ny - 1, r1) + 1):
                for c in range(max(0, c0), min(nx - 1, c1) + 1):
                    if tile[q, c] <= 0:
                        continue
                    px, py = min((c + 1) * S - GX, max(c * S - GX, x[i, 0])), min((q + 1) * S - GY, max(q * S - GY, x[i, 1]))
                    a, b = x[i, 0] - px, x[i, 1] - py
                    d2 = a * a + b * b
                    if d2 >= r[i] * r[i]:
                        continue
                    if k < len(out):
                        out[k, 0], out[k, 1], out[k, 2] = q, c, i
                        k += 1
                    tile[q, c] = 0
                    if d2 > 1e-9:
                        d = math.sqrt(d2)
                        nxs += a / d
                        nys += b / d
            d = math.sqrt(nxs * nxs + nys * nys)
            if d > 1e-6 and not ghost:
                a, b = nxs / d, nys / d
                vn = v[i, 0] * a + v[i, 1] * b
                if vn < 0:
                    v[i, 0] -= 2 * vn * a
                    v[i, 1] -= 2 * vn * b
    return k


WEAPONS = {                                                  # rule, name
    "more": ("Every 30 blocks = 1 *NEW BALL*", "New Balls"),
    "grow": ("The ball *GROWS* with every block", "The Growing Ball"),
    "split": ("Every 9 hits the ball *SPLITS*", "The Splitting Ball"),
    "bombs": ("Red blocks are *BOMBS*", "The Bombs"),
    "colour": ("One hit removes the *WHOLE COLOUR*", "Colour Chain"),
    "waves": ("Every 2 seconds a *SHOCK WAVE*", "Shock Waves"),
    "rain": ("It *RAINS* balls. How deep can they dig?", "The Rain"),
    "turning": ("Gravity *TURNS*. The balls dig everywhere", "Turning Dig"),
    "ghost": ("A *COMET* burns through every block", "The Comet"),
    "rockets": ("*ROCKETS* fly in from everywhere", "The Rockets"),
}


def smash(weapon, shape, size, seed, speed, longest=34.0):
    A, rng = Arena(shape), np.random.default_rng(seed)
    ny, nx = int(2 * GY / size), int(2 * GX / size)
    cy, cx = np.mgrid[0:ny, 0:nx]
    mid = np.stack([(cx + .5) * size - GX, (cy + .5) * size - GY], -1)
    tile = np.where(A.inside(mid.reshape(-1, 2), size * .3).reshape(ny, nx), 1, 0).astype(np.int64)
    start = np.array([A.mid[0], A.y0 + 40])
    if weapon not in ("rain", "rockets"):                    # begin at the edge: the middle would give the answer away at once
        w = rng.uniform(0, 6.28)
        for k in range(900, 0, -10):
            start = A.mid + np.array([math.cos(w), math.sin(w)]) * k
            if A.inside(start, 60)[0]:
                break
    tile[np.hypot(*(mid - start).transpose(2, 0, 1)) < (56 if weapon != "rain" else 110)] = 0
    total = int((tile > 0).sum())
    group = np.zeros((ny, nx), int)
    if weapon == "colour":
        noise = cv2.GaussianBlur(rng.random((ny, nx)).astype(np.float32), (0, 0), 1.5)
        lev = np.digitize(noise, np.quantile(noise, [.2, .4, .6, .8]))
        for q in range(5):
            _, lab = cv2.connectedComponents((lev == q).astype(np.uint8), connectivity=4)
            group += np.where(lev == q, lab * 5 + q, 0)
    bomb = (rng.random((ny, nx)) < (.045 if weapon == "bombs" else 0)) & (tile > 0)
    cap = 400
    x, v, r = np.zeros((cap, 2)), np.zeros((cap, 2)), np.full(cap, 13.0)
    n, sp = 1, 760.0 * speed
    q = rng.uniform(0, 6.28)
    x[0], v[0] = start, (sp * math.cos(q), sp * abs(math.sin(q)) + 60)
    if weapon == "grow":
        r[0] = 14
    if weapon == "ghost":
        r[0] = 17
    gone, pos, rad, ev, waves = np.full((ny, nx), 10 ** 9), [], [], [], []
    out, hits, t, f, done, g = np.zeros((4000, 3), np.int64), np.zeros(cap), 0.0, 0, 0, np.zeros(2)
    full_at, queue = None, []

    def boom(cx_, cy_, R, wave=True):
        nonlocal done
        m = (np.hypot(mid[..., 0] - cx_, mid[..., 1] - cy_) < R) & (tile > 0)
        for a, b in zip(*np.nonzero(m & bomb)):
            queue.append((f + 5, a, b))
        tile[m] = 0
        gone[m] = f + (np.hypot(mid[..., 0] - cx_, mid[..., 1] - cy_)[m] / 60).astype(int)
        done += int(m.sum())
        if wave:
            waves.append((f, cx_, cy_, R))
        ev.append((t, cx_, 1.0, True))
    while t < longest:
        if weapon in ("rain", "rockets"):
            g[:] = (0, 900 if weapon == "rain" else 0)
        if weapon == "turning":
            g[:] = (1000 * math.sin(1.1 * t * speed), 1000 * math.cos(1.1 * t * speed))
        k = _smash(x, v, r, n, tile, size, A.map, g, sp if weapon not in ("rain", "turning") else 0, 1 / FPS, out, weapon in ("ghost", "rockets") or weapon == "grow" and r[0] > 26)
        for a, b, i in out[:k].tolist():
            if gone[a, b] < 10 ** 9:
                continue
            gone[a, b] = f
            done += 1
            hits[i] += 1
            ev.append((t, mid[a, b, 0], .7, True))
            if bomb[a, b]:
                boom(*mid[a, b], 92)
            if weapon == "colour":
                m = (group == group[a, b]) & (tile > 0)
                tile[m] = 0
                gone[m] = f + (np.hypot(mid[..., 0] - mid[a, b, 0], mid[..., 1] - mid[a, b, 1])[m] / 14).astype(int)
                done += int(m.sum())
            born = weapon == "more" and done // 30 > (done - 1) // 30 or weapon == "split" and hits[i] % 9 == 0 or weapon == "bombs" and done % 90 == 0 or weapon == "colour" and done % 150 == 0
            if born and n < 150:
                w = rng.uniform(.5, 1.1)
                c, s_ = math.cos(w), math.sin(w)
                x[n], v[n], r[n] = x[i], (v[i, 0] * c - v[i, 1] * s_, v[i, 0] * s_ + v[i, 1] * c), r[i]
                n += 1
        for e in [e for e in queue if e[0] <= f]:
            queue.remove(e)
            boom(*mid[e[1], e[2]], 92)
        if weapon == "grow":
            r[0] = min(84, 16 + 2.2 * math.sqrt(done))
        if weapon == "ghost":
            r[0] = min(60, 17 + .9 * math.sqrt(done))
        if weapon in ("ghost", "grow"):
            if f % 20 == 0:                                  # a comet turns, it does not repeat its way
                w = rng.uniform(-.7, .7)
                v[0] = v[0] @ np.array([[math.cos(w), math.sin(w)], [-math.sin(w), math.cos(w)]])
        if weapon == "waves" and f and f % 120 == 0:
            for i in range(min(n, 14)):
                boom(*x[i], 104)
            for w in range(min(3, 16 - n)):
                x[n], v[n] = x[w % n], -v[w % n] @ np.array([[.8, .6], [-.6, .8]])
                n += 1
        if weapon in ("rain", "turning") and f % max(4, int(17 / speed) - f // 120) == 0 and n < 220:
            x[n], v[n], r[n] = start + (rng.uniform(-60, 60), 0), (rng.uniform(-300, 300), 200), 11
            n += 1
        if weapon == "rockets" and f % max(16, int(70 / speed) - f // 45) == 0:
            a = rng.uniform(0, 6.28)
            left = np.argwhere(tile > 0)
            to = mid[tuple(left[rng.integers(len(left))])] if len(left) else A.mid
            fr = to + np.array([math.cos(a), math.sin(a)]) * 330
            fr = fr if A.inside(fr, 20)[0] else A.mid
            i = n % 12
            x[i], v[i], r[i] = fr, (to - fr) / (np.hypot(*(to - fr)) + 1e-6) * 820, 15
            n = max(n, i + 1)
            if f > 30:
                boom(*to, 58 + 5 * min(6, t / 3))
        pos.append(x[:n].astype(np.float32))
        rad.append(r[:n].astype(np.float32))
        t += 1 / FPS
        f += 1
        if full_at is None and done >= (.86 if weapon in ("grow", "waves") else .93) * total:          # the last blocks fall on their own
            full_at = t
            m = tile > 0
            d = np.hypot(mid[..., 0] - A.mid[0], mid[..., 1] - A.mid[1])
            gone[m] = f + (d[m] / d[m].max() * 26).astype(int) if m.any() else 0
            tile[:] = 0
            break
    for _ in range(34):
        _smash(x, v, r, n, tile, size, A.map, g, sp, 1 / FPS, out, False)
        pos.append(x[:n].astype(np.float32))
        rad.append(r[:n].astype(np.float32))
    return dict(arena=A, gone=gone, pos=pos, rad=rad, ev=ev, waves=waves, total=total, full_at=full_at, bomb=bomb, group=group, size=size, t=t)


def tune_smash(weapon, shape, size, seed, goal):
    best, speed, rng = None, 1.0, np.random.default_rng(seed)
    for _ in range(9):
        s = int(rng.integers(1, 2 ** 31))
        q = smash(weapon, shape, size, s, speed, goal * 1.7)
        full = q["full_at"] or goal * 1.7 / max(.2, (q["gone"] < 10 ** 9).sum() / q["total"])
        bad = abs(full - goal) + (30 if q["full_at"] is None else 0)
        if best is None or bad < best[0]:
            best = (bad, s, speed)
        if bad < 2.5:
            break
        speed = float(np.clip(speed * (full / goal) ** .8, .5, 1.9))
    return best


class Break(Scene):
    """job: machine (weapon), shape, size, sim, speed, code, theme, options"""
    def __init__(self, job):
        super().__init__(job)
        j = job
        self.q = q = smash(j["machine"], j["shape"], j["size"], j["sim"], j["speed"])
        self.A, self.code, self.options = q["arena"], j["code"], j["options"]
        self.rule, self.name = WEAPONS[j["machine"]]
        self.names_, self.ask = quiz.names(j["theme"]), quiz.THEMES[j["theme"]][2]
        self.right = self.options.index(self.code)
        self.shown = len(q["pos"])
        self.length = self.shown + int(HOLD * FPS)
        self.art, self.total, self.bound = {}, q["total"], max(-self.A.x0, self.A.x1)
        ny, nx = q["gone"].shape
        cy, cx = np.mgrid[0:ny, 0:nx]
        h0 = self.rng.random()
        style = self.rng.choice(["rows", "rings", "wave"])
        d = cy / ny * .6 if style == "rows" else np.hypot(cx - nx / 2, cy - ny / 2) / nx if style == "rings" else .25 * np.sin(cx / 5) * np.cos(cy / 4)
        if j["machine"] == "colour":
            d = (q["group"] % 5) * .2 + .013 * (q["group"] // 5 % 3)
        hsv = np.stack([((h0 + d) % 1 * 179), np.full(d.shape, 190), 205 + 40 * ((cx + cy) % 2)], -1).astype(np.uint8)
        self.tiles = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        self.tiles[q["bomb"]] = (255, 40, 40)
        self.order = np.sort(q["gone"][q["gone"] < 10 ** 9])

    picture = lambda self, K: quiz.paint(self.code, self.A, __import__("random").Random(self.job["seed"] + 5), K)            # noqa: E731

    def draw(self, b, i):
        q, k, S, age = self.q, min(i, len(self.q["pos"]) - 1), self.q["size"], (i - self.shown) / FPS
        b.begin()
        if ("im", b.S) not in self.art:
            im = self.picture(b.S)
            m = np.zeros(im.shape[:2], np.uint8)
            cv2.fillPoly(m, [np.round((self.A.pts - (self.A.x0, self.A.y0)) * b.S * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
            self.art["im", b.S] = (im, m)
        im, m = self.art["im", b.S]
        b.paste(im, m, self.A.x0, self.A.y0)
        g = q["gone"]
        left = np.argwhere(g > i) if age < 0 else np.zeros((0, 2), int)
        left = left[g[left[:, 0], left[:, 1]] < 10 ** 9] if len(left) else left
        P0 = b.P(np.stack([left[:, 1] * S - GX, left[:, 0] * S - GY], 1)) // B.ONE if len(left) else []
        z = int(math.ceil(S * b.S)) - max(1, b.K)
        for (y, x), p in zip(left.tolist(), np.asarray(P0).tolist()):
            c = self.tiles[y, x].tolist()
            cv2.rectangle(b.img, (p[0], p[1]), (p[0] + z - 1, p[1] + z - 1), c, -1)
            cv2.line(b.img, (p[0], p[1]), (p[0] + z - 1, p[1]), [min(255, v + 60) for v in c], max(1, b.K))
        new = np.argwhere((g <= i) & (g > i - 14)) if age < .3 else []
        for y, x in np.asarray(new).tolist():                # broken blocks: they fall and shrink
            u = (i - g[y, x]) / 14
            s, c = S * .5 * (1 - u), self.tiles[y, x] * (1 - .6 * u) + 60 * (1 - u)
            p = np.array([(x + .5) * S - GX + math.sin(x * 9 + y) * 26 * u, (y + .5) * S - GY + 70 * u * u - 14 * u])
            a = u * 4 + x
            cv2.fillPoly(b.img, [b.P(p + np.array([(math.cos(a + w), math.sin(a + w)) for w in (.78, 2.35, 3.92, 5.5)]) * s * 1.4)], B.bgr(c), cv2.LINE_AA, B.SHIFT)
        for f, x, y, R in q["waves"]:
            u = (i - f) / 20
            if 0 <= u < 1:
                a = np.linspace(0, 6.283, 40)
                b.line(np.stack([x + np.cos(a) * R * ease(u), y + np.sin(a) * R * ease(u)], 1), np.array((255, 190, 90)) * (1 - u), 7 * (1 - u) + 1, True)
        if age < .4:
            hot = self.job["machine"] in ("ghost", "rockets")
            for back in range(6 if len(q["pos"][k]) < 40 else 2, 0, -1):
                o = q["pos"][max(0, k - 2 * back)]
                c = np.array((255, 120, 30) if hot else (255, 255, 255)) * (.5 - .07 * back)
                b.balls(o, q["rad"][max(0, k - 2 * back)] * (1 - .1 * back), np.tile(c, (len(o), 1)), False)
            b.balls(q["pos"][k], q["rad"][k], np.tile((255, 214, 60) if hot else (255, 255, 255), (len(q["pos"][k]), 1)), False)
        b.wall(self.A.pts, (235, 240, 255) if age < 0 else B.YELLOW, 7 if age < 0 else 8)
        if age >= 0:
            c = np.asarray(self.A.pts)
            for w in (0, .16):
                u = (age - w) / .7
                if 0 < u < 1:
                    b.line(c * (1 + .25 * ease(u)), np.asarray(B.YELLOW) * (1 - u), 9 * (1 - u) + 1, True)
        b.glow(.25)

    def hud(self, i):
        n = int(np.searchsorted(self.order, i, side="right"))
        age = (i - self.shown) / FPS
        left = max(0, len(self.order) - n)
        return self.base(rule=self.rule, label="BLOCKS LEFT", number=f"{left:,}", ask=self.ask, options=self.options, names=[self.names_[c] for c in self.options],
                         right=self.right if age >= .1 else None, age=age - .1, fill=n / len(self.order), bonus=3 if n < .25 * len(self.order) else 2 if n < .55 * len(self.order) else 1)

    def notes(self, N):
        end = self.shown / FPS
        for t, x, g, big in self.q["ev"]:
            N.hit(t, x, g, min(1.0, t / end), big)
        for w in range(4):
            N.hit(end + .02 + w * .1, 0, 1.0, .5 + w * .2, True)

    def best(self):
        return int(self.order[int(len(self.order) * .62)])

    def chapter(self):
        return f"{self.name} ({len(self.order):,} blocks)"


# ================================================================ SURVIVE
FIGHTS = {                                                   # rule, name, lives
    "gap": ("Fall out of the *GAP* and you are out", "The Gap", 1),
    "blade": ("Touch the *BLADE*, lose a life", "The Blade", 6),
    "laser": ("The *LASER* costs a life", "The Laser Dance", 9),
    "walls": ("Every *WALL HIT* costs a life", "Electric Walls", 22),
    "boxing": ("The *FASTER ONE* wins every hit", "Boxing", 8),
    "shrink": ("The *ARENA SHRINKS*. Red edge = out", "The Shrinking Ring", 1),
    "holes": ("*BLACK HOLES* open. Don't fall in", "Black Holes", 1),
    "lava": ("The *LAVA RISES*. Stay on top", "Rising Lava", 1),
    "saws": ("Two *SAWS* hunt them", "The Saw Hunt", 5),
    "bomb": ("Hold the *BOMB* at zero and you are out", "Pass the Bomb", 1),
}


ROOM = {"gap": "circle", "blade": "octagon", "laser": "hexagon", "walls": "square", "boxing": "wide", "shrink": "circle", "holes": "capsule", "lava": "square", "saws": "wide", "bomb": "circle"}


def fight(kind, n, seed, speed=1.0, longest=40.0):
    shape = ROOM[kind]
    A, rng = Arena(shape), np.random.default_rng(seed)
    s = Swarm(A, n)
    r = {"wide": 62.0, "capsule": 58.0}.get(shape, 54.0) * (1 if n <= 10 else .88)
    a = np.arange(n) * 6.283 / n + rng.uniform(0, 6)
    s.add(np.stack([np.cos(a), np.sin(a)], 1) * A.R * .62 * (1, .9) + A.mid, rng.uniform(-420, 420, (n, 2)), r)
    s.ew, s.eb, s.drag = 1.0, 1.0, 0.0
    s.g[:] = (0, 420 if kind in ("gap", "lava") else 0)
    lives, safe, ang, om = np.full(n, FIGHTS[kind][2]), np.zeros(n), rng.uniform(0, 6, n), np.zeros(n)
    alive, out_at = np.ones(n, bool), np.full(n, 10 ** 9)
    F, ev, extra, t, f = [], [], [], 0.0, 0
    a_ = build.Info()
    a_.R, a_.hx, a_.hy = A.R, A.x1, A.y1
    holes, hold, fuse, sent = [], int(rng.integers(n)), 5.0, np.zeros((n, 2))
    pace = 760 * speed

    def hurt(i, k=1):
        lives[i] -= k
        safe[i] = .7
        ev.append((t, float(s.x[i, 0]), 1.0, True))
        if lives[i] <= 0:
            out(i)

    def out(i):
        if alive[i] and alive.sum() > 1:
            alive[i] = False
            out_at[i] = f
            sent[i] = s.v[i]
            ev.append((t, float(s.x[i, 0]), 1.0, True))
        else:
            lives[i] = max(1, lives[i])
    while t < longest and alive.sum() > 1:
        dead = np.nonzero(~alive)[0]
        s.x[dead], s.v[dead] = np.stack([-650 + dead * 3.0, np.full(len(dead), -555.0)], 1), 0     # parked outside
        s.r[dead], s.r[alive] = .5, r
        x = {}
        s.machine(np.zeros((0, 5)), np.zeros((0, 5)), True)
        if kind in ("blade", "laser", "saws"):
            fn = {"blade": build.star, "laser": build.two_lasers, "saws": build.saws}[kind]
            k = speed * (.55 + .03 * t)
            m0, m1 = np.asarray(fn(t * k, a_), float), np.asarray(fn((t + 1 / FPS) * k, a_), float)
            if kind == "blade":
                z = .5 + min(.5, t * .022)
                m0[:, :4] *= z
                m1[:, :4] *= z
            s.machine(m0, m1, kind != "laser")
            x["segs"] = m0.astype(np.float32)
        s.step()
        t += 1 / FPS
        safe -= 1 / FPS
        I = np.nonzero(alive)[0]
        sp = np.hypot(*s.v[I].T)[:, None] + 1e-6
        if s.g[1] == 0:
            s.v[I] *= 1 + (pace / sp - 1) * .03
            stuck = sp[:, 0] < 60
            s.v[I[stuck]] += rng.uniform(-300, 300, (stuck.sum(), 2))
        else:                                                # with gravity the floor is a trampoline
            up = s.hw[I] > 40
            s.v[I[up]] = s.v[I[up]] / sp[up] * np.clip(sp[up], 640, 900) + rng.uniform(-90, 90, (up.sum(), 2))
        for i in I:
            if s.hb[i] > 150 or s.hw[i] > 150:
                ev.append((t, float(s.x[i, 0]), .5, False))
            om[i] = om[i] * .985 + (s.v[i, 0] / r) * .015
            ang[i] += om[i] / FPS
        if kind == "gap":
            w = .30 + .012 * t
            q = .9 * t * speed
            x["gap"] = (q, w)
            for i in I:
                p = s.x[i]
                if A.R - np.hypot(*p) < r + 7 and abs((math.atan2(p[1], p[0]) - q + math.pi) % 6.2832 - math.pi) < w - .05:
                    out(i)
        elif kind in ("blade", "laser", "saws"):
            for i in I:
                if s.hs[i] > 0 and safe[i] <= 0:
                    hurt(i)
        elif kind == "walls":
            for i in I:
                if s.hw[i] > 60:
                    hurt(i)
        elif kind == "boxing":
            v = np.hypot(*s.v.T)
            for c, i in enumerate(I):
                for j in I[c + 1:]:
                    if s.hb[i] > 60 and s.hb[j] > 60 and np.hypot(*(s.x[i] - s.x[j])) < 2 * r + 6 and safe[i] <= .3 and safe[j] <= .3:
                        k = i if v[i] < v[j] else j
                        hurt(k)
                        s.v[k] *= 1.35
        elif kind == "shrink":
            R = max(62.0, A.R * math.exp(-.085 * speed * max(0, t - 1.5)))
            x["R"] = R
            for i in I:
                if np.hypot(*s.x[i]) > R:
                    out(i)
        elif kind == "holes":
            if f % int(200 / speed) == 40:
                for _ in range(20):
                    p = rng.uniform((-500, -260), (500, 260))
                    if all(np.hypot(*(p - s.x[i])) > 130 for i in I):
                        holes.append((f, *p))
                        break
            x["holes"] = [(px, py, min(1, (f - q) / 40) * (1 - max(0, (f - q - 260) / 40))) for q, px, py in holes if f - q < 300]
            for px, py, z in x["holes"]:
                for i in I:
                    d = s.x[i] - (px, py)
                    m = np.hypot(*d) + 1e-6
                    if m < 210 * z:
                        s.v[i] -= d / m * 17 * z
                    if m < 40 * z:
                        out(i)
        elif kind == "lava":
            y = A.y1 - 20 - max(0, t - 2) * 33 * speed
            x["lava"] = y
            for i in I:
                if s.x[i, 1] + r > y and s.v[i, 1] > 0:
                    s.v[i, 1] = -rng.uniform(560, 860)
                    if safe[i] <= 0:
                        lives[i] -= 1
                        safe[i] = .4
                        if t > 3 and rng.random() < .16 or y < -A.y1 * .3:
                            out(i)
        elif kind == "bomb":
            fuse -= 1 / FPS
            for j in I:
                if j != hold and np.hypot(*(s.x[j] - s.x[hold])) < 2 * r + 5 and safe[hold] <= 0:
                    safe[j], hold = .5, int(j)
                    ev.append((t, float(s.x[j, 0]), .9, True))
                    break
            if fuse <= 0:
                out(hold)
                left = np.nonzero(alive)[0]
                hold = int(left[np.argmax(np.hypot(*(s.x[left] - s.x[hold]).T))])
                fuse = max(1.6, 3.2 - .16 * t) / speed
            x["bomb"] = (hold, fuse)
        F.append((s.x.astype(np.float32).copy(), ang.copy(), lives.copy(), alive.copy(), safe.copy()))
        extra.append(x)
        f += 1
    return dict(arena=A, F=F, extra=extra, ev=ev, r=r, out_at=out_at, sent=sent, winner=int(np.argmax(alive)), t=t, done=alive.sum() == 1)


def tune_fight(kind, n, seed, goal):
    best, speed, rng = None, 1.0, np.random.default_rng(seed)
    for _ in range(14):
        s = int(rng.integers(1, 2 ** 31))
        q = fight(kind, n, s, speed, goal * 1.8)
        o = np.sort(q["out_at"][q["out_at"] < 10 ** 9]) / FPS
        late = o[-1] - o[-2] if len(o) > 1 else 0            # a real duel at the end
        bad = abs(q["t"] - goal) * .8 + (30 if not q["done"] else 0) + (3 if late < 1.0 else 0) + max(0, (o[0] if len(o) else 9) - (6 if FIGHTS[kind][2] == 1 else 13))
        if best is None or bad < best[0]:
            best = (bad, s, speed)
        if bad < 3:
            break
        speed = float(np.clip(speed * (q["t"] / goal) ** .6, .28, 2.0))
    return best


class Survive(Scene):
    """job: machine (kind of fight), sim, speed, players [codes], theme"""
    def __init__(self, job):
        super().__init__(job)
        j = job
        self.codes = j["players"]
        self.q = fight(j["machine"], len(self.codes), j["sim"], j["speed"])
        self.A, self.kind = self.q["arena"], j["machine"]
        self.rule, self.name, self.lives = FIGHTS[self.kind]
        self.names_ = j["names"]
        self.code = self.codes[self.q["winner"]]
        self.shown = len(self.q["F"])
        self.length = self.shown + int(HOLD * FPS)
        self.bound = max(-self.A.x0, self.A.x1)
        h = self.rng.randrange(180)
        self.edge = cv2.cvtColor(np.uint8([[[h, 130, 255]]]), cv2.COLOR_HSV2RGB)[0, 0].astype(float)

    def draw(self, b, i):
        q, k, age = self.q, min(i, self.shown - 1), (i - self.shown) / FPS
        X, ang, lives, alive, safe = q["F"][k]
        e, A, r = q["extra"][k], self.A, q["r"]
        b.begin()
        if "lava" in e:
            y = e["lava"]
            u = np.linspace(A.x0, A.x1, 40)
            top = np.stack([u, y + 9 * np.sin(u / 40 + k / 9)], 1)
            cv2.fillPoly(b.img, [b.P(np.vstack([top, [(A.x1, A.y1), (A.x0, A.y1)]]))], (225, 62, 12), cv2.LINE_AA, B.SHIFT)
            b.line(top, (255, 205, 60), 9)
        for x, y, z in e.get("holes", ()):
            for w, c in ((1.5, (60, 20, 110)), (1.2, (120, 50, 210)), (1.0, (0, 0, 0))):
                b.balls([(x, y)], 52 * z * w + .5, [c], False)
        a = np.linspace(0, 6.2832, 90)
        if "R" in e:
            c = np.stack([np.cos(a), np.sin(a)], 1)
            ring = np.concatenate([b.P(A.pts), b.P(c * e["R"])[::-1]])
            cv2.fillPoly(b.img, [ring], (86, 10, 20), cv2.LINE_AA, B.SHIFT)
            b.line(c * e["R"], (255, 60, 60), 7, True)
        if "gap" in e:
            g, w = e["gap"]
            u = np.linspace(g + w, g - w + 6.2832, 120)
            b.line(np.stack([np.cos(u), np.sin(u)], 1) * (A.R + 4), self.edge, 9)
        else:
            b.wall(A.pts, (255, 70, 70) if self.kind == "walls" else self.edge, 9 if self.kind == "walls" else 7)
        if "segs" in e and age < 0:
            b.segs(e["segs"], self.kind != "laser", (255, 60, 60))
        im = lambda c: quiz.icon(c, 200)                                                                           # noqa: E731
        if ("ic",) not in self.__dict__.setdefault("art", {}):
            self.art["ic",] = [im(c) for c in self.codes]
        ic = self.art["ic",]
        for j in range(len(X)):
            if alive[j]:
                if age >= 0:
                    continue
                if safe[j] > .25 and self.lives > 1 and k // 3 % 2:
                    b.balls([X[j]], r * 1.12, [(255, 60, 60)], False)
                b.sprite(ic[j], X[j], 2 * r, ang[j])
                if self.lives > 1:                           # its lives as a small bar
                    n = lives[j] / self.lives
                    b.line([(X[j][0] - 30, X[j][1] - r - 13), (X[j][0] + 30, X[j][1] - r - 13)], (60, 60, 70), 9)
                    b.line([(X[j][0] - 30, X[j][1] - r - 13), (X[j][0] - 30 + 60 * n, X[j][1] - r - 13)], B.GREEN if n > .5 else B.YELLOW if n > .25 else B.RED, 9)
                if e.get("bomb", (-1,))[0] == j:
                    b.sprite(quiz.icon("1f4a3", 160), X[j] + (0, -r - 24), 62)
                    B.middle(b.img, B.words(f"{max(0, e['bomb'][1]):.1f}", int(40 * b.S), B.YELLOW if e["bomb"][1] > 1 else B.RED, stroke=int(5 * b.S)), *(b.P(X[j] + (0, -r - 78)) / B.ONE))
            else:
                u = (i - q["out_at"][j]) / 40
                if 0 <= u < 1:                               # out: flies away and gets small
                    p = q["F"][max(0, q["out_at"][j] - 1)][0][j]
                    d = p / (np.hypot(*p) + 1e-6) if self.kind in ("gap", "shrink") else np.array([0, .5 * u * 3])
                    b.sprite(ic[j], p + d * 150 * u, 2 * r * (1 - .75 * u), ang[j] + 5 * u, 1 - u)
                    a_ = np.stack([np.cos(a), np.sin(a)], 1)
                    b.line(p + a_ * (r + 90 * ease(u)), np.array((255, 80, 60)) * (1 - u), 8 * (1 - u) + 1, True)
        if age >= 0:
            w = q["winner"]
            z = ease(age / .5)
            p = X[w] * (1 - z) + A.mid * z
            for v in range(12):
                g = v * .5236 + age * .7
                cv2.fillPoly(b.img, [b.P([p, p + 380 * z * np.array((math.cos(g), math.sin(g))), p + 380 * z * np.array((math.cos(g + .24), math.sin(g + .24)))])], B.bgr((90, 74, 10)), cv2.LINE_AA, B.SHIFT)
            b.sprite(ic[w], p, 2 * r * (1 + 3.2 * z) * (1 + .06 * math.exp(-4 * age) * math.sin(15 * age)), (1 - z) * ang[w])
            b.sprite(quiz.icon("1f451", 200), p + (0, -r * 4.3 * z - r), 190 * z + 1, 0)
        b.glow(.5)

    def side(self, b, x, y, w):
        """who is still in"""
        i = self.at
        k, K, n = min(i, self.shown - 1), b.K, len(self.codes)
        lives, alive = self.q["F"][k][2], self.q["F"][k][3]
        age = (i - self.shown) / FPS
        f = b.full
        cols = 5 if b.tall or n > 9 else 4
        if not b.tall:
            t = B.fit(f"*{self.names_[self.q['winner']].upper()}* WINS!", 44 * K, w, accent=B.GREEN) if age >= 0 else B.words("PICK YOUR *WINNER!*", 34 * K, accent=B.YELLOW)
            B.put(f, t, x, y)
        d = w / cols
        for j, c in enumerate(self.codes):
            cx, cy = x + (j % cols + .5) * d, y + (62 * K if not b.tall else 20 * K) + (j // cols + .5) * d * 1.08
            on = alive[j]
            win = age >= 0 and j == self.q["winner"]
            B.rounded(f, cx - d * .44, cy - d * .46, cx + d * .44, cy + d * .46, 14 * K, B.bgr((22, 84, 48) if win else (34, 37, 46)))
            B.middle(f, quiz.icon(c, int(d * .62)), cx, cy - d * .06, 1.0 if on else .22)
            if not on:
                e = d * .26
                for s in (-1, 1):
                    cv2.line(f, (int(cx - e), int(cy - e * s - d * .06)), (int(cx + e), int(cy + e * s - d * .06)), B.RED, 6 * K, cv2.LINE_AA)
            elif self.lives > 1:
                n_ = lives[j] / self.lives
                cv2.line(f, (int(cx - d * .3), int(cy + d * .36)), (int(cx - d * .3 + d * .6 * n_), int(cy + d * .36)), B.GREEN if n_ > .5 else B.YELLOW if n_ > .25 else B.RED, 6 * K, cv2.LINE_AA)

    def hud(self, i):
        self.at = i
        n = int(self.q["F"][min(i, self.shown - 1)][3].sum())
        return self.base(rule=self.rule, label="STILL IN", number=f"{n}/{len(self.codes)}", side=self.side)

    def notes(self, N):
        end = self.shown / FPS
        for t, x, g, big in self.q["ev"]:
            N.hit(t, x, g, min(1.0, t / end), big)
        for w in range(4):
            N.hit(end + .02 + w * .1, 0, 1.0, .5 + w * .2, True)

    def best(self):
        o = np.sort(self.q["out_at"])
        return int(max(20, o[len(o) // 3] + 6))

    def chapter(self):
        return f"{self.name}: {len(self.codes)} fighters"


# ================================================================ WAR
@njit(cache=True)
def _war(x, v, r, team, n, own, S, wall, speed, dt, lost, ghost):
    h, ny, nx, k = dt / 8, own.shape[0], own.shape[1], 0
    for s in range(8):
        for i in range(n):
            if team[i] < 0:
                continue
            sp = math.sqrt(v[i, 0] ** 2 + v[i, 1] ** 2) + 1e-9
            x[i, 0] += v[i, 0] / sp * speed[team[i]] * h
            x[i, 1] += v[i, 1] / sp * speed[team[i]] * h
            d, a, b = _sd(wall, x[i, 0], x[i, 1])
            if d < r[i]:
                x[i, 0] += a * (r[i] - d)
                x[i, 1] += b * (r[i] - d)
                vn = v[i, 0] * a + v[i, 1] * b
                if vn < 0:
                    v[i, 0] -= 2 * vn * a
                    v[i, 1] -= 2 * vn * b
            c0, c1 = int((x[i, 0] - r[i] + GX) / S), int((x[i, 0] + r[i] + GX) / S)
            r0, r1 = int((x[i, 1] - r[i] + GY) / S), int((x[i, 1] + r[i] + GY) / S)
            ax = ay = 0.0
            for q in range(max(0, r0), min(ny - 1, r1) + 1):
                for c in range(max(0, c0), min(nx - 1, c1) + 1):
                    if own[q, c] < 0 or own[q, c] == team[i]:
                        continue
                    px, py = min((c + 1) * S - GX, max(c * S - GX, x[i, 0])), min((q + 1) * S - GY, max(q * S - GY, x[i, 1]))
                    a, b = x[i, 0] - px, x[i, 1] - py
                    d2 = a * a + b * b
                    if d2 < r[i] * r[i]:
                        lost[own[q, c]] += 1
                        own[q, c] = team[i]
                        k += 1
                        if d2 > 1e-9:
                            d = math.sqrt(d2)
                            ax += a / d
                            ay += b / d
            d = math.sqrt(ax * ax + ay * ay)
            if d > 1e-6 and not ghost:
                a, b = ax / d, ay / d
                vn = v[i, 0] * a + v[i, 1] * b
                if vn < 0:
                    v[i, 0] -= 2 * vn * a
                    v[i, 1] -= 2 * vn * b
    return k


WARS = {                                                     # rule, name
    "pong": ("Every hit steals *1 BLOCK* of land", "Land War"),
    "army": ("More land = *MORE BALLS*", "The Armies"),
    "speed": ("The *SMALLEST* land gets the fastest ball", "The Comeback"),
    "bombs": ("Every 4 seconds a *BOMB* for everyone", "Bomb War"),
    "giant": ("More land = a *BIGGER BALL*", "The Giants"),
    "brush": ("Every ball is a *PAINT BRUSH*", "Paint War"),
    "swap": ("Every 6 seconds the balls *CHANGE PLACES*", "The Swap"),
}


def war(kind, shape, teams, size, seed, speed=1.0, secs=21.0):
    A, rng = Arena(shape), np.random.default_rng(seed)
    ny, nx = int(2 * GY / size), int(2 * GX / size)
    cy, cx = np.mgrid[0:ny, 0:nx]
    mid = np.stack([(cx + .5) * size - GX, (cy + .5) * size - GY], -1)
    ok = A.inside(mid.reshape(-1, 2), size * .3).reshape(ny, nx)
    a0 = rng.uniform(0, 6.28)
    own = np.where(ok, ((np.arctan2(mid[..., 1] - A.mid[1], mid[..., 0] - A.mid[0]) - a0) % 6.2832 / 6.2832 * teams).astype(int) % teams, -1).astype(np.int64)
    cap = 120
    x, v, r, team = np.zeros((cap, 2)), np.zeros((cap, 2)), np.full(cap, 20.0), np.full(cap, -1)
    each = {"pong": 4, "army": 1, "speed": 2, "bombs": 2, "giant": 2, "brush": 1, "swap": 3}[kind]
    n, t, f = teams * each, 0.0, 0
    for j in range(n):
        i = j % teams
        w = a0 + (i + .5) * 6.2832 / teams + (j // teams - (each - 1) / 2) * .16
        x[j], team[j], r[j] = A.mid + np.array([math.cos(w), math.sin(w)]) * A.R * .6, i, 26
        q = rng.uniform(0, 6.28)
        v[j] = math.cos(q), math.sin(q)
    luck = rng.uniform(.75, 1.35, teams)
    base = 1500.0 * speed
    pace, lost = np.full(teams, base), np.zeros(teams, np.int64)
    F, ev, waves, total = [], [], [], int(ok.sum())
    share = np.bincount(own[ok], minlength=teams) / total
    while t < secs:
        k = _war(x, v, r, team, n, own, size, A.map, pace * (1 + .02 * t), 1 / FPS, lost, kind == "brush")
        share = np.bincount(own[ok], minlength=teams) / total
        if k:
            ev.append((t, float(x[f % teams, 0]), .5 + min(.5, k / 20), k > 6))
        for i in range(teams):
            if share[i] <= 0:
                team[:n][team[:n] == i] = -1
        if f % 170 == 0:
            luck = np.clip(luck * rng.uniform(.5, 1.9, teams), .5, 2.0)
        if kind != "speed":                                  # form of the day: every few seconds another team is strong
            pace = base * luck
        if kind == "speed":
            pace = base * luck * np.clip(1.9 - 1.8 * share * teams / 2, .55, 2.1)
        if kind == "giant":
            r[:n] = np.clip(12 + 34 * share[np.maximum(0, team[:n])] * teams / 2, 10, 60)
        if kind == "army":
            for i in range(teams):
                if (team[:n] == i).sum() < min(18, int(share[i] ** 1.5 * teams * 9)) and f % 12 == 0 and n < cap and share[i] > 0:
                    j = int(np.nonzero(team[:n] == i)[0][0]) if (team[:n] == i).any() else None
                    if j is not None:
                        q = rng.uniform(0, 6.28)
                        x[n], v[n], team[n], r[n] = x[j], (math.cos(q), math.sin(q)), i, 15
                        n += 1
        if kind == "bombs" and f and f % 240 == 0:
            for i in range(n):
                if team[i] >= 0:
                    own[ok & (np.hypot(mid[..., 0] - x[i, 0], mid[..., 1] - x[i, 1]) < 150)] = team[i]
                    waves.append((f, x[i, 0], x[i, 1], int(team[i])))
            ev.append((t, 0, 1.0, True))
        if kind == "swap" and f and f % 360 == 0:
            on = np.nonzero(team[:n] >= 0)[0]
            x[on] = x[np.roll(on, 1)]
            ev.append((t, 0, 1.0, True))
            waves += [(f, x[i, 0], x[i, 1], int(team[i])) for i in on]
        if kind == "brush" and f % 25 == 0:
            for i in range(n):
                w = rng.uniform(-.8, .8)
                v[i] = v[i] @ np.array([[math.cos(w), math.sin(w)], [-math.sin(w), math.cos(w)]])
        F.append((own.astype(np.int8), x[:n].astype(np.float32), team[:n].copy(), r[:n].astype(np.float32), share))
        t += 1 / FPS
        f += 1
        if share.max() > .985:
            break
    lead = [int(q[4].argmax()) for q in F[60:]]
    s = np.sort(share)
    H = np.array([q[4] for q in F])
    return dict(arena=A, move=float((H.max(0) - H.min(0)).max()), F=F, ev=ev, waves=waves, size=size, winner=int(share.argmax()), t=t, changes=int((np.diff(lead) != 0).sum()), close=float(s[-1] - s[-2]))


def tune_war(kind, shape, teams, size, seed, goal):
    """an open fight: many changes of the leader, a close end"""
    best, rng = None, np.random.default_rng(seed)
    for _ in range(14):
        s = int(rng.integers(1, 2 ** 31))
        q = war(kind, shape, teams, size, s, 1.0, goal)
        bad = max(0, 4 - q["changes"]) * .5 + (0 if .01 < q["close"] < .3 else 1) + max(0, goal - 4 - q["t"]) * .5 + max(0, 1.1 / teams - q["move"]) * 20
        if best is None or bad < best[0]:
            best = (bad, s, 1.0)
        if bad < .6:
            break
    return best


class War(Scene):
    """job: machine (kind of war), shape, size, sim, players, theme"""
    def __init__(self, job):
        super().__init__(job)
        j = job
        self.codes, self.names_, self.kind = j["players"], j["names"], j["machine"]
        self.q = war(j["machine"], j["shape"], len(self.codes), j["size"], j["sim"], j["speed"], j["secs"])
        self.A = self.q["arena"]
        self.rule, self.name = WARS[self.kind]
        self.code = self.codes[self.q["winner"]]
        self.shown = len(self.q["F"])
        self.length = self.shown + int(HOLD * FPS)
        self.bound = max(-self.A.x0, self.A.x1)
        n, h0 = len(self.codes), self.rng.random()
        hs = np.uint8([[[int((h0 + i / n) % 1 * 179), 200, 225 if i % 2 else 190] for i in range(n)]])
        self.cols = cv2.cvtColor(hs, cv2.COLOR_HSV2RGB)[0].astype(float)
        self.art = {}

    def draw(self, b, i):
        q, k, age, S = self.q, min(i, self.shown - 1), (i - self.shown) / FPS, self.q["size"]
        own, X, team, r, share = q["F"][k]
        b.begin()
        lut = np.vstack([self.cols, [(0, 0, 0)]]).astype(np.uint8)
        im = lut[own]
        chk = np.add.outer(np.arange(own.shape[0]), np.arange(own.shape[1])) % 2
        im = (im * (1 - .10 * chk[..., None])).astype(np.uint8)
        if age >= 0:                                         # the winner's land shines, the rest gets dark
            im = np.where((own == q["winner"])[..., None], im, (im * (1 - .72 * ease(age / .4))).astype(np.uint8))
        z = S * b.S
        w, h = int(round(own.shape[1] * z)), int(round(own.shape[0] * z))
        big = cv2.resize(im, (w, h), interpolation=cv2.INTER_NEAREST)
        x0, y0 = int(round(b.ox - GX * b.S)), int(round(b.oy - GY * b.S))
        H, W = b.img.shape[:2]
        a, c = max(0, -x0), max(0, -y0)
        e, d = min(w, W - x0), min(h, H - y0)
        if ("m", b.S) not in self.art:
            m = np.zeros((H, W), np.uint8)
            cv2.fillPoly(m, [b.P(self.A.pts)], 255, cv2.LINE_AA, B.SHIFT)
            self.art["m", b.S] = cv2.merge([m] * 3)
        m = self.art["m", b.S][y0 + c:y0 + d, x0 + a:x0 + e]
        old = b.img[y0 + c:y0 + d, x0 + a:x0 + e]
        b.img[y0 + c:y0 + d, x0 + a:x0 + e] = cv2.add(cv2.multiply(big[c:d, a:e], m, scale=1 / 255), cv2.multiply(old, cv2.bitwise_not(m), scale=1 / 255))
        for f, x, y, t in q["waves"]:
            u = (i - f) / 24
            if 0 <= u < 1:
                g = np.linspace(0, 6.283, 40)
                b.line(np.stack([x + np.cos(g) * 150 * ease(u), y + np.sin(g) * 150 * ease(u)], 1), np.array((255, 255, 255)) * (1 - u), 9 * (1 - u) + 1, True)
        if "ic" not in self.art:
            self.art["ic"] = [quiz.icon(c, 200) for c in self.codes]
        first = set()
        if age < 0:
            for p, t, s in zip(X, team, r):
                if t < 0:
                    continue
                b.balls([p], s * 1.18, [(255, 255, 255)], False)
                b.sprite(self.art["ic"][t], p, max(2 * s, 34 if t in first else 40), 0)
                first.add(t)
        b.wall(self.A.pts, (255, 255, 255), 8)
        if age >= 0:
            u = ease(age / .5)
            b.balls([self.A.mid], 175 * u + 1, [(255, 255, 255)], False)
            b.sprite(self.art["ic"][q["winner"]], self.A.mid, 270 * u + 1, 0)
            b.sprite(quiz.icon("1f451", 200), self.A.mid + (0, -225 * u), 170 * u + 1, 0)

    def side(self, b, x, y, w):
        i = self.at
        share = self.q["F"][min(i, self.shown - 1)][4]
        age, K, f = (i - self.shown) / FPS, b.K, b.full
        if not b.tall:
            t = B.fit(f"*{self.names_[self.q['winner']].upper()}* WINS!", 44 * K, w, accent=B.GREEN) if age >= 0 else B.words("PICK YOUR *TEAM!*", 34 * K, accent=B.YELLOW)
            B.put(f, t, x, y)
        n = len(self.codes)
        d = min(92, 380 / n) * K if not b.tall else min(76, 330 / n) * K
        for j in range(n):
            y0 = y + (60 * K if not b.tall else 0) + j * d
            on = share[j] > 0
            B.middle(f, quiz.icon(self.codes[j], int(d * .82)), x + d * .45, y0 + d * .5, 1.0 if on else .25)
            L = w - d - 130 * K
            B.rounded(f, x + d, y0 + d * .24, x + d + L, y0 + d * .76, d * .2, (34, 37, 46))
            B.rounded(f, x + d, y0 + d * .24, x + d + max(d * .5, L * min(1, share[j] / max(.5, share.max()))), y0 + d * .76, d * .2, B.bgr(self.cols[j]))
            t = B.words(f"{100 * share[j]:.0f}%" if on else "OUT", int(d * .42), B.WHITE if on else B.RED)
            B.put(f, t, x + w - 118 * K, y0 + d * .5 - t.shape[0] * .46)

    def hud(self, i):
        self.at = i
        left = max(0.0, (self.shown - i) / FPS)
        return self.base(rule=self.rule, label="TIME LEFT", number=f"{left:.1f}", side=self.side)

    def notes(self, N):
        end = self.shown / FPS
        for t, x, g, big in self.q["ev"]:
            N.hit(t, x, g, min(1.0, t / end), big)
        for w in range(4):
            N.hit(end + .02 + w * .1, 0, 1.0, .5 + w * .2, True)

    def best(self):
        return int(self.shown * .55)

    def chapter(self):
        return f"{self.name}: {len(self.codes)} teams"
