"""The voice of every world, and the sounds of the scenes. In space there is no sound: a voice is made from the real facts of a world:
its size gives the pitch (large = deep), its kind the colour (star, gas, ice, rock, air, ocean ...), its day the speed of the waves."""
import math

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

from cosmos import data as D

SR = 48000


def T(s):
    return np.arange(int(s * SR)) / SR


def noise(n, rng, lo, hi):
    return sosfilt(butter(2, [lo, min(hi, 20000)], "band", fs=SR, output="sos"), rng.standard_normal(n)) * math.sqrt(9000 / (hi - lo + 300))


def env(t, a, r):
    """in a seconds up, r seconds down at the end"""
    return np.clip(t / a, 0, 1) ** 1.5 * np.clip((t[-1] - t) / r, 0, 1) ** 1.8


def sweep(f):
    return np.sin(2 * np.pi * np.cumsum(f) / SR)


def pitch(q):
    """Mimas = high (620 Hz), Jupiter = deep (75 Hz), giant stars = under 45 Hz"""
    return float(np.clip(620 * (max(q["km"], 60) / 396) ** -.36, 34, 700))


def tuned(f, root):
    """the nearest note of the music's scale: a voice never sounds wrong with the chords"""
    c = [root * 2 ** (o + n / 12) for o in range(-3, 5) for n in (0, 2, 4, 7, 9)]
    return min(c, key=lambda x: abs(math.log(x / f)))


def low(y, hz):
    return sosfilt(butter(2, hz, "low", fs=SR, output="sos"), y)


def voice(key, sec=3.6, root=110.0):
    """-> stereo. A soft tone, no hiss: the size gives the pitch, the kind the colour, the spin the slow waves"""
    q = D.A[key]
    rng = np.random.default_rng(sum(map(ord, key)) * 97)
    t, k = T(sec), q["kind"]
    f, day = tuned(max(pitch(q), 55.0), root), abs(q.get("day") or 100.0)
    wave = 1 + .16 * np.sin(2 * np.pi * float(np.clip(12 / day, .2, 1.2)) * t)
    s = lambda m, a, d=0.0: a * np.sin(2 * np.pi * f * m * t + .6 * np.sin(2 * np.pi * .35 * t + m)) * np.exp(-d * t)             # noqa: E731
    if k == "star":                                          # warm and deep, like an organ far away
        y = s(1, .6) + s(2, .42) + s(3, .20) + s(4, .10)
    elif k == "hole":                                        # sinks slowly
        g = 2 * f * np.exp(-.10 * t)
        y = .6 * sweep(g) + .35 * sweep(g * 1.5) + .12 * sweep(g * 2)
    elif k in ("gas", "ice"):                                # wide and round; ice with a little glass on top
        y = s(1, .5) + s(1.5, .28) + s(2, .30) + s(3, .10) + (s(6, .06, 1.6) + s(8, .04, 2.0) if k == "ice" else 0)
    elif k == "earth":                                       # a warm chord
        y = s(1, .42) + s(1.25, .20) + s(1.5, .28) + s(2, .22) + s(4, .04, 1.2)
    elif k in ("air", "exo"):                                # breathing
        y = (s(1, .5) + s(2, .26) + s(3, .08)) * (.72 + .28 * np.sin(2 * np.pi * .55 * t))
    else:                                                    # moons and rocky worlds: small soft bells
        y = s(1, .55, .9) + s(2, .22, 1.5) + s(3, .07, 2.4)
    y = low(y * wave, 1500) * env(t, .30, min(2.0, sec * .6))
    y = y / (np.sqrt(np.mean(y ** 2)) + 1e-9) * .018
    d = int(.012 * SR)
    return np.stack([y, .8 * y + .2 * np.concatenate([np.zeros(d), y[:-d]])], 1)


def note(f, sec, soft=5.0, bright=.35):
    t = T(sec)
    return (np.sin(2 * np.pi * f * t) + bright * np.sin(4 * np.pi * f * t) * np.exp(-3 * t) + .15 * np.sin(2 * np.pi * f * 3.01 * t) * np.exp(-7 * t)) * np.exp(-soft * t) * np.clip(t / .004, 0, 1) * np.clip((sec - t) / .02, 0, 1)


SCALE = (0, 2, 4, 7, 9, 12, 14, 16, 19, 21, 24)


def add(y, at, s, gain=1.0, pan=0.0):
    a = int(at * SR)
    if a < 0 or a >= len(y):
        return
    s = s if s.ndim == 2 else np.stack([s * (1 - max(0, pan) * .6), s * (1 + min(0, pan) * .6)], 1)
    n = min(len(s), len(y) - a)
    y[a:a + n] += s[:n] * gain


def scene(events, sec, root):
    """all sounds of one scene: quiet, in tune with the music. Two voices never start closer than 1.2 s"""
    rng, y = np.random.default_rng(int(sec * 1000)), np.zeros((int(sec * SR), 2))
    order, last = 0, -9.0
    for e in sorted(events, key=lambda e: e[0]):
        at, k, a = e[0], e[1], e[2:]
        p = rng.uniform(-.4, .4)
        up = root * 2 ** (SCALE[min(order, 10)] / 12) * 2
        if k == "voice":
            if at - last > 1.2:
                add(y, at, voice(a[0], root=root))
                last = at
        elif k == "whoosh":                                  # only a breath
            t = T(1.5)
            add(y, at, low(noise(len(t), rng, 90, 500), 600) * np.sin(np.pi * t / 1.5) ** 3, .022 * (.6 + .4 * a[0]), p)
        elif k in ("land", "finish", "arrive"):
            order += 1
            add(y, at, low(note(up, 2.2, 2.4, .2), 2600), .070, p)
            t = T(.4)
            add(y, at, np.sin(2 * np.pi * (50 + 30 * np.exp(-22 * t)) * t) * np.exp(-10 * t) * np.clip(t / .006, 0, 1), .10 if k == "land" else .05)
            if at - last > 1.2:
                add(y, at + .05, voice(a[0], 2.4, root), .8)
                last = at
        elif k == "tick":
            add(y, at, low(note(root * 2 ** (SCALE[a[0] % 11] / 12) * 2, 1.4, 3.4, .15), 2400), .050, (a[0] % 4 - 1.5) / 2)
        elif k == "stop":
            add(y, at, low(note(up, 1.8, 2.8, .2), 2600), .070, p)
            order += 1
        elif k == "rise":
            t = T(a[0])
            add(y, at, sweep(root * 2 ** (t / a[0])) * env(t, 2.0, 1.2), .012)
        elif k == "learn":                                   # the answer: two soft bells
            add(y, at, low(note(root * 4, 3.0, 1.7, .2), 2600), .060, -.3)
            add(y, at + .28, low(note(root * 6, 3.2, 1.6, .2), 2600), .050, .3)
        elif k == "go":
            add(y, at, low(note(root * 4, 1.4, 2.6, .2), 2600), .080)
        elif k == "count":
            for j in range(3):
                add(y, .2 + j * .72, low(note(root * 2, .8, 5, .2), 2400), .060)
    return y


def pad(sec, root, seed, highs=()):
    """the music: smooth warm chords, a quiet bass, a slow soft piano line. Each video has its own"""
    rng, y = np.random.default_rng(seed), np.zeros((int(sec * SR), 2))
    full = lambda x: max([math.exp(-((x - h) / 9.0) ** 2) for h in highs] or [0.0])                            # noqa: E731   1 = a big moment of the picture
    r2 = np.random.default_rng(seed + 5)
    bars = [((0, 7, 12, 16), (9, 16, 21, 24), (5, 12, 17, 21), (7, 14, 19, 23)), ((0, 7, 14, 16), (5, 12, 16, 21), (9, 16, 19, 24), (7, 12, 14, 19)), ((9, 16, 21, 24), (5, 12, 17, 21), (0, 7, 12, 16), (7, 14, 19, 23)),
            ((0, 7, 11, 16), (4, 11, 16, 19), (5, 12, 16, 21), (7, 12, 14, 19)), ((5, 12, 16, 21), (7, 14, 19, 23), (4, 11, 16, 19), (9, 16, 19, 24))]
    first = int(rng.integers(5))
    L = float(rng.choice((6.4, 7.2, 8.0)))
    line = [int(x) for x in rng.permutation(4)] + [int(x) for x in rng.permutation(4)]
    at, i = 0.0, 0
    while at < sec:
        u = full(at + L / 2)                                 # the music grows with the picture, and every 8 bars it takes another way
        t, ch = T(L + 3.5), bars[(first + i // 8 * 2) % 5][i % 4]
        s = np.zeros((len(t), 2))
        for n in ch:
            f = root * 2 ** (n / 12)
            for c in range(2):
                for det in (-.0016, .0014):                  # several slightly different strings make it soft
                    p = rng.uniform(0, 6)
                    s[:, c] += .5 * np.sin(2 * np.pi * f * (1 + det * (1 + c * .3)) * t + p) + .16 * np.sin(4 * np.pi * f * (1 + det) * t + p) + .05 * np.sin(6 * np.pi * f * (1 - det) * t + p)
        add(y, at, s * env(t, 2.6, 3.4)[:, None], .027 + .012 * u)
        if u > .35:                                          # high soft strings and a second, lighter piano voice
            hi = sum(np.sin(2 * np.pi * root * 4 * 2 ** (n / 12) * (1 + d) * t + r2.uniform(0, 6)) for n in ch[1:3] for d in (-.0012, .0013))
            add(y, at, low(hi, 2400) * env(t, 3.0, 3.6), .0085 * u)
            for j in range(0, 8, 1 if u > .7 else 2):
                add(y, at + (j + .5) * L / 8, low(note(root * 4 * 2 ** (ch[(j * 3) % 4] / 12), 2.6, 2.3, .10), 2600), .020 * u, -.5 * math.sin(j * 1.9))
        b = root * 2 ** (ch[0] % 12 / 12) * (1 if root * 2 ** (ch[0] % 12 / 12) < 130 else .5)
        add(y, at, np.sin(2 * np.pi * b * t) * env(t, 1.2, 3.4), .046 + .016 * u)
        for j in range(8):                                   # the piano: eight slow steps, some left out
            if rng.random() < (.45 if i == 0 else .62 + .25 * u):
                f = root * 2 * 2 ** (ch[line[j]] / 12)
                add(y, at + j * L / 8 + rng.uniform(0, .025), low(note(f, 3.6, 1.7, .16), 2600), .050 * rng.uniform(.7, 1.0), .6 * math.sin(j * 1.9))
        at, i = at + L, i + 1
    n = int(2.0 * SR)
    y[:n] *= np.linspace(0, 1, n)[:, None]
    return y


def room(y, seed=1, sec=2.6, wet=.22):
    rng = np.random.default_rng(seed)
    t = T(sec)
    out = []
    for c in range(2):
        h = noise(len(t), rng, 150, 5200) * np.exp(-3.2 * t)
        h /= np.sqrt(np.sum(h ** 2))
        out.append(y[:, c] + wet * fftconvolve(y[:, c], h)[:len(y)])
    return np.stack(out, 1)
