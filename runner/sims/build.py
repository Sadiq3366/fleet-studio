"""BUILD: one ball touches a machine and splits. Thousands of balls later they lie still and a hidden picture appears.

The simulation runs first and remembers everything (Record). Then every ball gets the colour the picture has where the ball
ends up, so nothing is painted over: the picture really builds itself. REWIND plays such a record backwards: a pile of
loose balls flies up out of a drain and becomes the picture.
"""
import math

import numpy as np

from swarm import FPS, Arena, Swarm

TAU = 2 * math.pi


def bar(x0, y0, x1, y1, w=5.0):
    return (x0, y0, x1, y1, w)


def ring(cx, cy, R, n=18, w=4.0, a0=0.0, part=1.0):
    a = a0 + np.linspace(0, TAU * part, n + 1)
    p = np.stack([cx + R * np.cos(a), cy + R * np.sin(a)], 1)
    return [bar(*p[i], *p[i + 1], w) for i in range(n)]


def poly(pts, w=4.0):
    return [bar(*pts[i], *pts[(i + 1) % len(pts)], w) for i in range(len(pts))]


def spin(pts, a, c=(0, 0)):
    p = np.asarray(pts, float)
    return np.stack([p[:, 0] * math.cos(a) - p[:, 1] * math.sin(a) + c[0], p[:, 0] * math.sin(a) + p[:, 1] * math.cos(a) + c[1]], 1)


def beam(a, R, c=(0, 0), r0=0.0, w=4.0):
    return bar(c[0] + r0 * math.cos(a), c[1] + r0 * math.sin(a), c[0] + R * math.cos(a), c[1] + R * math.sin(a), w)


def tri(u):
    """0 -> 1 -> 0 -> 1 ... at constant speed"""
    u = u % 2
    return u if u < 1 else 2 - u


# ---- machines: f(t, a) with a.R = largest circle in the arena, a.hx / a.hy = half size; (0, 0) = its middle
def laser(t, a):
    return [beam(2.6 * t, 700)]


def two_lasers(t, a):
    return [beam(1.7 * t, 700), beam(1.7 * t + math.pi, 700), beam(1.7 * t + 1.57, 700), beam(1.7 * t + 4.71, 700)]


def scanner(t, a):
    y = a.hy * (1 - 2 * tri(.55 * t))
    return [bar(-a.hx, y, a.hx, y, 4)]


def side_scanner(t, a):
    x = a.hx * (1 - 2 * tri(.62 * t + .5))
    return [bar(x, -a.hy, x, a.hy, 4)]


def cross_scanner(t, a):
    return scanner(t * .72, a) + side_scanner(t * .8, a)


def radar(t, a):
    return ring(0, 0, 12 + 700 * ((.62 * t) % 1), 40, 4)


def zigzag(t, a):
    x = a.hx * (1 - 2 * tri(.5 * t))
    y = np.linspace(-a.hy, a.hy, 13)
    p = [(x + (46 if i % 2 else -46), q) for i, q in enumerate(y)]
    return [bar(*p[i], *p[i + 1], 4) for i in range(12)]


def lightning(t, a):
    """strikes at another place twice a second"""
    k = int(t * 2.2)
    if t * 2.2 - k > .42:
        return [bar(0, -2000, 1, -2000, 4)] * 10
    g = np.random.default_rng(k * 7 + 3)
    x = a.hx * .92 * math.sin(k * 2.4)
    p = [(x + g.uniform(-34, 34), q) for q in np.linspace(-a.hy, a.hy, 11)]
    return [bar(*p[i], *p[i + 1], 5) for i in range(10)]


def snake(t, a):
    x = np.linspace(-a.hx, a.hx, 25)
    y = a.hy * .72 * math.sin(.9 * t) + 70 * np.sin(x / 85 + 4 * t)
    return [bar(x[i], y[i], x[i + 1], y[i + 1], 4) for i in range(24)]


def spinner(t, a):
    return [beam(1.9 * t + k * TAU / 4, a.R * .97, w=6) for k in range(4)]


def propeller(t, a):
    return [beam(2.7 * t + k * TAU / 3, a.R * .8, w=8) for k in range(3)]


def pegs(t, a):
    out = []
    for j in range(6):
        for i in range(-7, 8):
            x, y = (i + .5 * (j % 2)) * 104, -a.hy * .62 + j * a.hy * .27
            if abs(x) < a.hx - 30:
                out.append(bar(x, y, x + .1, y, 9))
    return out


def pendulum(t, a):
    s = math.sin(2.1 * t) * 1.15
    x, y = math.sin(s) * a.hy * 1.62, -a.hy + math.cos(s) * a.hy * 1.62
    return [bar(0, -a.hy, x, y, 5)] + ring(x, y, 52, 14, 5)


def press(t, a):
    y = -a.hy + 1.8 * a.hy * (.5 - .5 * math.cos(3.4 * t)) ** 2
    return [bar(-a.hx, y, a.hx, y, 9)] + [bar(x, y, x, -a.hy - 60, 6) for x in (-a.hx * .5, a.hx * .5)]


def wipers(t, a):
    s = .95 * math.sin(2.2 * t)
    return [bar(x, a.hy, x + math.sin(s * k) * a.hy * 1.35, a.hy - math.cos(s * k) * a.hy * 1.35, 6) for x, k in ((-a.hx * .42, 1), (a.hx * .42, -1))]


def pistons(t, a):
    out, w = [], 2 * a.hx / 5
    for i in range(5):
        y = a.hy - 20 - a.hy * .8 * max(0.0, math.sin(2.6 * t + i * 1.9)) ** 2
        x = -a.hx + (i + .5) * w
        out += [bar(x - w * .3, y, x + w * .3, y, 9), bar(x, y, x, a.hy + 60, 6)]
    return out


def gears(t, a):
    out = []
    for x, k in ((-a.R * .47, 1), (a.R * .47, -1)):
        p = [(((a.R * .46) if i % 4 < 2 else a.R * .35) * math.cos(i * TAU / 32), ((a.R * .46) if i % 4 < 2 else a.R * .35) * math.sin(i * TAU / 32)) for i in range(32)]
        out += poly(spin(p, 1.5 * t * k + (0 if k > 0 else TAU / 16), (x, a.hy * .12)), 4)
    return out


def triangle(t, a):
    return poly(spin([(a.R * .62 * math.cos(k * TAU / 3), a.R * .62 * math.sin(k * TAU / 3)) for k in range(3)], 1.7 * t), 5)


def box(t, a):
    s = a.R * .36
    return poly(spin([(-s, -s), (s, -s), (s, s), (-s, s)], 1.3 * t, (math.cos(1.1 * t) * a.R * .42, math.sin(1.1 * t) * a.R * .42)), 5)


def orbit(t, a):
    out = []
    for k in range(5):
        q = 1.6 * t + k * TAU / 5
        out += ring(math.cos(q) * a.R * .66, math.sin(q) * a.R * .66, a.R * .13, 12, 5)
    return out


def star(t, a):
    p = [(a.R * (.74 if i % 2 == 0 else .3) * math.cos(i * TAU / 10), a.R * (.74 if i % 2 == 0 else .3) * math.sin(i * TAU / 10)) for i in range(10)]
    return poly(spin(p, 1.5 * t), 5)


def saws(t, a):
    out = []
    for x0, k in ((-1, 1), (1, -1)):
        c = (x0 * a.hx * .8 * math.cos(1.3 * t), a.hy * .36 * k)
        out += poly(spin([(a.R * (.2 if i % 2 else .27) * math.cos(i * TAU / 20), a.R * (.2 if i % 2 else .27) * math.sin(i * TAU / 20)) for i in range(20)], 5 * t * k, c), 4)
    return out


def scissors(t, a):
    s = .5 + .45 * math.sin(3.0 * t)
    return [bar(k * math.sin(s) * -a.hy * .5, a.hy * .3 + math.cos(s) * a.hy * .5, k * math.sin(s) * a.hy * 1.2, a.hy * .3 - math.cos(s) * a.hy * 1.2, 6) for k in (-1, 1)]


def pinball(t, a):
    out = []
    for i, (x, y) in enumerate(((-.5, -.42), (.5, -.42), (0, -.05), (-.5, .34), (.5, .34))):
        out += ring(x * a.R * 1.25 + 34 * math.sin(2 * t + i), y * a.R, a.R * (.13 + .03 * math.sin(6 * t + 2 * i)), 14, 5)
    return out


def swing_door(t, a):
    s = .8 * math.sin(1.8 * t)
    return [bar(k * a.hx, 0, k * (a.hx - math.cos(s) * a.hx * .92), math.sin(s) * a.hx * .92, 6) for k in (-1, 1)]


def rake(t, a):
    x, y = a.hx * .6 * math.sin(1.5 * t), a.hy * (.34 + .3 * math.sin(2.3 * t))
    return [bar(x - 210, y - 120, x + 210, y - 120, 6)] + [bar(x + i * 70, y - 120, x + i * 70, y + 60, 5) for i in range(-3, 4)]


def windmill(t, a):
    out = []
    for x, k in ((-a.hx * .5, 1), (a.hx * .5, -1)):
        out += [beam(2.4 * t * k + i * TAU / 3, min(a.hx * .47, a.hy * .8), (x, 0), w=6) for i in range(3)]
    return out


def none(t, a):
    return []


# key: function, solid, mult, pause after a split, rule (*red word*), chapter name, world
M = {
    "laser": (laser, 0, 2, .30, "Every ball the *LASER* cuts splits in 2", "The Laser", {}),
    "two_lasers": (two_lasers, 0, 2, .45, "*FOUR LASERS* turn. Every cut makes 2 balls", "Four Lasers", {}),
    "scanner": (scanner, 0, 3, .40, "Every ball the *SCANNER* sees becomes 3", "The Scanner", {}),
    "side_scanner": (side_scanner, 0, 2, .30, "A *WALL OF LIGHT* doubles every ball", "Wall of Light", {}),
    "cross_scanner": (cross_scanner, 0, 2, .30, "Two *SCANNERS* cross. Every touch doubles", "Cross Scanner", {}),
    "radar": (radar, 0, 2, .35, "Every *SHOCK WAVE* doubles the balls", "The Shock Wave", {}),
    "zigzag": (zigzag, 0, 2, .30, "The *ZIGZAG* cuts every ball in 2", "The Zigzag", {}),
    "lightning": (lightning, 0, 3, .30, "*LIGHTNING* turns 1 ball into 3", "Lightning Strike", {}),
    "snake": (snake, 0, 2, .35, "The *SNAKE* bites every ball in 2", "The Snake", {}),
    "spinner": (spinner, 1, 2, .32, "Every ball the *SPINNER* hits splits in 2", "The Spinner", {"g_turn": .5}),
    "propeller": (propeller, 1, 2, .30, "The *PROPELLER* doubles every ball it hits", "The Propeller", {"g_turn": .5}),
    "pegs": (pegs, 1, 2, .22, "Every *PEG* a ball hits makes 2 balls", "The Peg Board", {"g": 900}),
    "pendulum": (pendulum, 1, 2, .28, "The *WRECKING BALL* doubles every ball", "The Wrecking Ball", {}),
    "press": (press, 1, 3, .40, "The *PRESS* turns every ball into 3", "The Press", {}),
    "wipers": (wipers, 1, 2, .30, "Every ball the *WIPERS* touch splits in 2", "The Wipers", {}),
    "pistons": (pistons, 1, 2, .32, "Every *PISTON* kick doubles the balls", "The Pistons", {}),
    "gears": (gears, 1, 2, .30, "The *GEARS* turn 1 ball into 2", "The Gears", {}),
    "triangle": (triangle, 1, 2, .42, "The *TRIANGLE* doubles every ball it hits", "The Triangle", {}),
    "box": (box, 1, 2, .55, "The *FLYING BOX* doubles every ball", "The Flying Box", {}),
    "orbit": (orbit, 1, 2, .28, "Five *MOONS* double every ball they hit", "The Five Moons", {"g_turn": .5}),
    "star": (star, 1, 2, .30, "The *STAR* splits every ball in 2", "The Star", {"g_turn": .5}),
    "saws": (saws, 1, 2, .28, "Two *SAWS* cut every ball in 2", "The Saws", {"g_turn": .5}),
    "scissors": (scissors, 1, 2, .28, "The *SCISSORS* cut every ball in 2", "The Scissors", {}),
    "pinball": (pinball, 1, 2, .24, "Every *BUMPER* hit makes 2 balls", "Pinball", {"g_turn": .5}),
    "swing_door": (swing_door, 1, 2, .32, "The *SWING DOORS* double every ball", "The Swing Doors", {"g_turn": .5}),
    "rake": (rake, 1, 2, .30, "The *RAKE* doubles every ball it touches", "The Rake", {}),
    "windmill": (windmill, 1, 2, .30, "Two *WINDMILLS* double every ball", "The Windmills", {"g_turn": .5}),
    "black_hole": (laser, 0, 2, .30, "Gravity pulls to the *MIDDLE*. The laser doubles", "The Black Hole", {"pull": 620, "g": 0}),
    "wall_magnet": (radar, 0, 2, .35, "Gravity pulls to the *WALL*. Waves double the balls", "Outside Gravity", {"pull": -520, "g": 0}),
    "clock": (none, 0, 2, 1.45, "Every *TICK* of the clock doubles the balls", "The Clock", {"tick": 1.45}),
    "turning": (none, 0, 2, .30, "Gravity keeps *TURNING*. Every wall hit makes 2", "Turning Gravity", {"g_turn": 1.25, "wall": 1}),
    "moon": (none, 0, 3, .55, "*ZERO GRAVITY*. Every wall hit makes 3", "Zero Gravity", {"g": 0, "wall": 1, "late": 1}),
    "crash": (none, 0, 2, 1.15, "When two balls *CRASH* they become 4", "The Crash", {"g": 0, "ball": 1, "start": 2, "late": 1}),
    "quake": (none, 0, 2, .30, "An *EARTHQUAKE* throws them. Wall hits double", "The Earthquake", {"quake": 1, "wall": 1}),
}
LASER = {"laser", "two_lasers", "scanner", "side_scanner", "cross_scanner", "radar", "zigzag", "lightning", "snake", "black_hole", "wall_magnet"}
CALM = ("moon", "crash")


class Record:
    """everything the pictures and the sound need"""
    def __init__(self, arena):
        self.arena, self.pos, self.segs, self.ev, self.facts = arena, [], [], [], {}

    @property
    def frames(self):
        return len(self.pos)


def world(w, t, s, full):
    """gravity at time t"""
    g = w.get("g", 700.0)
    if w.get("late") and full:
        g = 700.0
    gx = 0.0
    if "g_turn" in w and not full:
        q = w["g_turn"] * t
        gx, g = 760 * math.sin(q), 760 * math.cos(q)
    if "quake" in w and not full:
        k = int(t / .55)
        q = [math.pi / 2, -.4, math.pi + .4, math.pi / 2][k % 4]
        gx, g = 1100 * math.cos(q), (1100 if k % 2 == 0 else -900) * abs(math.sin(q)) + 200
    s.g[:] = (gx, g)
    s.pull = w.get("pull", 0.0)


class Info:
    pass


def simulate(machine, shape, balls, seed, speed=1.0, quick=False, longest=30.0):
    """-> Record. quick = only until the arena is full (to find a good seed)"""
    f, solid, mult, pause, _, _, w = M[machine]
    A, rng = Arena(shape), np.random.default_rng(seed)
    a = Info()
    a.R = A.R
    a.hx, a.hy = (A.x1 - A.x0) / 2, (A.y1 - A.y0) / 2
    c = np.array([(A.x0 + A.x1) / 2, (A.y0 + A.y1) / 2]) if machine not in ("laser", "two_lasers", "spinner", "propeller", "gears", "triangle", "box", "orbit", "star", "radar", "pinball", "black_hole", "wall_magnet") else A.mid
    r = math.sqrt(.868 * A.area / (balls * math.pi))
    s = Swarm(A, balls)
    cool = np.zeros(balls)
    k0 = w.get("start", 1)
    p = [A.mid + (rng.uniform(-60, 60) + (i - (k0 - 1) / 2) * 300, -A.R * .35) for i in range(k0)]
    q = rng.uniform(0, TAU)
    s.add(p, [(700 * math.cos(q + i * math.pi), 420 * math.sin(q + i * math.pi)) for i in range(k0)], r)
    R = Record(A)
    R.r, R.tick, R.hue = r, [], 0
    big0 = 15.0                                              # a single small ball would be lost in the big arena: it is drawn larger
    t, full_at, still = 0.0, None, 0

    def segs(u):
        x = np.asarray(f(u * speed, a), float).reshape(-1, 5)
        if len(x):
            x = x + (c[0], c[1], c[0], c[1], 0)
        return x
    size = lambda n: r + (max(r, big0) - r) * max(0.0, 1 - n / 260)                                                   # noqa: E731
    while True:
        n = s.n
        full = full_at is not None
        world(w, t * speed, s, full)
        s.r[:n] = size(n)
        crowd = n / balls
        s.drag = .02 + (.9 * crowd if not full else min(9.0, 1.5 + 6 * (t - full_at)))
        if full:
            s.eb = 0.0
            s.ew = .2
        a0 = segs(t) if not full else np.zeros((0, 5))
        s.machine(a0, segs(t + 1 / FPS) if not full else a0, bool(solid))
        s.step()
        t += 1 / FPS
        cool[:n] -= 1 / FPS
        R.segs.append(a0.astype(np.float32))
        if not full:
            if "tick" in w:
                hit = np.zeros(n, bool)
                if int(t * speed / w["tick"]) > int((t - 1 / FPS) * speed / w["tick"]):
                    hit[:] = True
                    R.tick.append(t)
            elif w.get("wall"):
                hit = s.hw[:n] > 45
            elif w.get("ball"):
                hit = s.hb[:n] > 90
            else:
                hit = s.hs[:n] > 0
            i = np.nonzero(hit & (cool[:n] <= 0))[0]
            if len(i):
                room = balls - n
                kid = np.repeat(i, mult - 1)[:room]
                cool[i] = pause / speed if "tick" not in w else 0
                sp = np.maximum(np.hypot(*s.v[i].T), 330)[:, None]
                d = s.v[i] / (np.hypot(*s.v[i].T)[:, None] + 1e-6)
                q = rng.uniform(.25, .6, len(i))
                cs, sn = np.cos(q), np.sin(q)
                left = np.stack([d[:, 0] * cs - d[:, 1] * sn, d[:, 0] * sn + d[:, 1] * cs], 1)
                right = np.stack([d[:, 0] * cs + d[:, 1] * sn, -d[:, 0] * sn + d[:, 1] * cs], 1)
                calm = 1 - .75 * crowd                       # a full arena must not explode
                s.v[i] = left * sp * calm
                j = np.searchsorted(i, kid)
                back = np.where(np.arange(len(kid))[:, None] % max(1, mult - 1) == 0, right[j], -d[j])
                k = s.add(s.x[kid] + back * s.r[kid][:, None] * .9, back * sp[j] * calm, size(n))
                cool[k] = pause / speed if "tick" not in w else 0
                for e in i[:6]:
                    R.ev.append((t, float(s.x[e, 0]), min(1.0, .45 + float(sp[np.searchsorted(i, e), 0]) / 1500), True))
            if s.n >= balls:
                full_at = t
                if quick:
                    break
        if n < 60:
            for e in np.nonzero(s.hw[:n] > 170)[0][:3]:
                R.ev.append((t, float(s.x[e, 0]), .4, False))
        R.pos.append(s.x[:s.n].astype(np.float32))
        if full:
            still = still + 1 if np.hypot(*s.v[:s.n].T).mean() < 10 else 0
            if t - full_at > 1.0 and (still > 6 or t - full_at > 2.4):
                break
        elif t > longest:
            break
    n1 = [i for i, p in enumerate(R.pos) if len(p) >= 2 * k0]
    R.facts = dict(full_at=full_at, first=(n1[0] / FPS if n1 else 99), half=next((i / FPS for i, p in enumerate(R.pos) if len(p) > 60), 99), seconds=t, balls=s.n)
    R.full_at = full_at
    return R


def tune(machine, shape, balls, seed, goal, tries=6):
    """try seeds and speeds without pictures until the arena fills up in about `goal` seconds and the start is not boring
    -> (penalty, seed, speed)"""
    best, speed, rng = None, 1.0, np.random.default_rng(seed)
    for k in range(tries):
        s = int(rng.integers(1, 2 ** 31))
        R = simulate(machine, shape, balls, s, speed, True, goal * 1.6)
        q = R.facts
        full = q["full_at"] or goal * 1.6 * math.log(balls) / math.log(max(3, q["balls"]))
        bad = abs(full - goal) + 2.5 * max(0, q["first"] - 1.3) + max(0, q["half"] - .5 * goal) + (30 if q["full_at"] is None else 0)
        if best is None or bad < best[0]:
            best = (bad, s, speed)
        if bad < 3:
            break
        speed = float(np.clip(speed * (full / goal) ** .8, .45, 2.2))
    return best


def drain(shape, balls, seed, kind):
    """a full arena runs empty. Played backwards the balls come back and become the picture"""
    A, rng = Arena(shape), np.random.default_rng(seed)
    r = math.sqrt(.868 * A.area / (balls * math.pi))
    d = 2 * r * 1.02
    g = np.array([(x + (d / 2 if j % 2 else 0), y) for j, y in enumerate(np.arange(A.y0, A.y1, d * .866)) for x in np.arange(A.x0, A.x1 + d, d)])
    g = g[A.inside(g, r * .9)]
    n0 = len(g)
    s = Swarm(A, n0)
    s.add(g, 0, r)
    ids = np.arange(n0)
    R = Record(A)
    R.r, R.tick, R.ids, R.n0, R.start = r, [], [], n0, g.astype(np.float32)
    t, secs = 0.0, 17.0
    L, Rr = A.width(A.y1 - 60)
    hole = {"drain": [(0, 74)], "drains": [(L * .62, 52), (Rr * .62, 52)], "corner": [(Rr * .86, 78)], "blast": [(0, 86)], "vortex": [(0, 0)], "lift": [(0, 80)], "shake": [(L * .5, 50), (0, 50), (Rr * .5, 50)]}[kind]
    a = Info()
    a.R, a.hx, a.hy = A.R, (A.x1 - A.x0) / 2, (A.y1 - A.y0) / 2
    c = np.array([(A.x0 + A.x1) / 2, (A.y0 + A.y1) / 2])
    while s.n > 0 and t < 26:
        n = s.n
        wait = t < .9                                        # backwards this is the moment the picture stands still
        s.g[:] = (0, 0 if wait else 900)
        s.pull, s.drag = 0.0, .05
        seg = np.zeros((0, 5))
        if kind == "lift":
            s.g[:] = (0, 0 if wait else -900)
        if kind == "shake" and not wait:
            s.g[:] = (900 * math.sin(9 * t), 900 + 500 * math.sin(13 * t))
        if kind == "vortex":
            s.g[:] = 0
            s.pull = 0 if wait else 900
            s.v[:n] += 0 if wait else np.stack([-s.x[:n, 1], s.x[:n, 0]], 1) * .010
        if kind == "blast" and .9 <= t < .9 + 1 / FPS:
            q = s.x[:n] - (0, A.y1 * .4)
            s.v[:n] = q / (np.hypot(*q.T)[:, None] + 30) * rng.uniform(500, 1500, (n, 1))
            R.tick.append(t)
        if kind in ("drains", "corner", "drain") and not wait and t > 5:
            f = {"drains": spinner, "corner": wipers, "drain": propeller}[kind]
            seg = np.asarray(f(t - 5, a)) + (c[0], c[1], c[0], c[1], 0)
            nx = np.asarray(f(t - 5 + 1 / FPS, a)) + (c[0], c[1], c[0], c[1], 0)
            s.machine(seg, nx, True)
        s.step()
        R.pos.append(s.x[:n].astype(np.float32))
        R.ids.append(ids.copy())
        R.segs.append(seg.astype(np.float32))
        t += 1 / FPS
        if not wait:
            y1 = -A.y0 if kind == "lift" else A.y1
            grow = 1 + max(0, t - 9) * .35                   # nothing may stay behind
            gone = np.zeros(n, bool)
            for hx, hw in hole:
                gone |= (np.hypot(*(s.x[:n]).T) < 78 * grow) if kind == "vortex" else (np.abs(s.x[:n, 0] - hx) < hw * grow) & ((-s.x[:n, 1] if kind == "lift" else s.x[:n, 1]) > y1 - 26 * grow)
            for e in np.nonzero(gone)[0][:2]:
                R.ev.append((t, float(s.x[e, 0]), .55, True))
            if t > secs:
                gone |= rng.random(n) < .05
            if gone.any():
                s.keep(~gone)
                ids = ids[~gone]
    R.facts = dict(seconds=t, balls=n0)
    # backwards
    T = t
    R.pos, R.ids, R.segs = R.pos[::-1], R.ids[::-1], R.segs[::-1]
    R.ev = [(T - e[0], *e[1:]) for e in R.ev][::-1]
    R.tick = [T - q for q in R.tick]
    R.full_at = T - .9
    return R


DRAINS = {
    "drain": ("Time runs *BACKWARDS*. What was it?", "Rewind"),
    "drains": ("Two *HOLES* give everything back", "Two Holes"),
    "corner": ("They climb *BACK UP* into place", "The Way Back"),
    "blast": ("An *EXPLOSION* in reverse", "Reverse Explosion"),
    "lift": ("The balls fall *UP* and *DOWN* again", "Upside Down"),
    "shake": ("An earthquake in *REVERSE*", "Reverse Earthquake"),
}
