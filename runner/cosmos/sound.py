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
        elif k == "swell":                                   # a new kind of thing: one deep breath
            t = T(5.0)
            f = tuned(55.0, root)
            add(y, at, np.sin(2 * np.pi * f * t) * np.sin(np.pi * t / 5) ** 2 + .3 * np.sin(4 * np.pi * f * t) * np.sin(np.pi * t / 5) ** 3, .045)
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


# open space: soft chords that share most of their tones (half tones over the deep tone). They melt into each other, so one hears a change of colour, no tune
SOFT = [((0, 7, 12, 14, 19, 24, 28), (-3, 9, 12, 16, 19, 24, 28), (0, 7, 12, 17, 19, 24, 29), (-5, 7, 14, 16, 19, 23, 28)),
        ((0, 7, 12, 15, 19, 22, 26), (-4, 8, 12, 15, 19, 24, 27), (-7, 5, 12, 15, 20, 22, 27), (-2, 10, 14, 17, 19, 22, 26)),
        ((0, 7, 12, 14, 19, 21, 28), (-7, 9, 12, 16, 19, 21, 28), (-3, 7, 12, 16, 19, 24, 28), (-7, 9, 12, 14, 17, 24, 28)),
        ((-3, 9, 12, 16, 19, 23, 28), (0, 7, 12, 16, 19, 23, 26), (-7, 9, 12, 16, 19, 24, 31), (0, 7, 12, 14, 19, 24, 31)),
        ((0, 7, 12, 17, 19, 24, 26), (-4, 8, 12, 15, 19, 24, 31), (0, 7, 12, 15, 19, 26, 31), (-2, 10, 14, 17, 22, 24, 29))]


def choir(f, rng, tilt, wide=4.0, size=2 ** 19, rate=24000):
    """many soft voices on one tone, as a loop without a seam: every overtone is a narrow band instead of a single line (left and right are different)"""
    fr, a = np.fft.rfftfreq(size, 1 / rate), np.zeros(size // 2 + 1)
    for k in range(1, 24):
        g = f * k
        if g > 5200:
            break
        w = g * (2 ** (wide / 1200) - 1) * .5 + .07
        i, j = np.searchsorted(fr, (g - 5 * w, g + 5 * w))
        a[i:j] += k ** -tilt / math.sqrt(w) * np.exp(-.5 * ((fr[i:j] - g) / w) ** 2)
    out = [np.fft.irfft(a * np.exp(1j * rng.uniform(0, 6.2832, len(a))), size) for _ in range(2)]
    return np.stack([z / z.std() for z in out], 1).astype(np.float32)


def space(sec, root, seed, highs=(), hook=0.0, hits=(), steps=()):
    """the sound of open space: a large, warm, soft choir of tones that breathes very slowly. No beat, no tune, no single noise. The preview at the start is one
    deep sound that grows from cut to cut and then goes away"""
    rng, n = np.random.default_rng(seed), int(sec * SR)
    while root > 150:
        root /= 2
    while root < 112:
        root *= 2
    S2, m = 24000, int(sec * 24000) + 2
    tq = np.arange(0, sec + 1, .25)                          # all slow movements are made in steps of a quarter second
    ease = lambda u: np.clip(u, 0, 1) ** 2 * (3 - 2 * np.clip(u, 0, 1))                                        # noqa: E731
    big = sum((np.exp(-((tq - h) / 12.0) ** 2) for h in highs), np.zeros(len(tq))).clip(0, 1)
    chords, at, i, play = SOFT[int(rng.integers(len(SOFT)))], max(0.0, hook - .1), 0, {}
    while at < sec:                                          # when is which tone heard: a tone that is also in the next chord just stays
        L = float(rng.uniform(15, 20))
        e = ease((tq - at) / (5.0 if i == 0 else 7.0)) * ease((at + L + 7.0 - tq) / 7.0)
        for h in chords[i % 4]:
            play[h] = np.maximum(play.get(h, 0), e)
        at, i = at + L, i + 1
    lay, t = np.zeros((m, 2), np.float32), np.arange(m, dtype=np.float32) / S2
    for h, e in sorted(play.items()):
        f = root * 2 ** (h / 12)
        g = (.62 if f < 125 else 1.0) * min(1.0, (640 / f) ** .9)
        p, q = rng.uniform(13, 29), rng.uniform(0, 6.28)
        e = e * (.74 + .26 * np.sin(6.283 * tq / p + q)) * g * (1 + .16 * big)
        light = np.clip(.50 + .32 * np.sin(6.283 * tq / rng.uniform(19, 47) + rng.uniform(0, 6.28)) + .30 * big, 0, 1)                        # the sound opens and closes
        for tilt, w in ((2.3, e * (1 - .5 * light)), (1.15, e * .52 * light)):
            z = choir(f, rng, tilt)
            a = np.interp(t, tq, w).astype(np.float32)
            o = int(rng.integers(len(z)))
            b = 0
            while b < m:                                     # the loop, piece by piece
                k = min(len(z) - o, m - b)
                lay[b:b + k] += z[o:o + k] * a[b:b + k, None]
                b, o = b + k, 0
    for c in range(2):
        lay[:, c] = low(low(lay[:, c] - np.float32(lay[:, c].mean()), 1750 * SR / S2), 2300 * SR / S2)        # nothing sharp
    y, x = np.zeros((n, 2), np.float32), np.arange(n) * (S2 / SR)
    for c in range(2):
        y[:, c] = np.interp(x, np.arange(m), lay[:, c]) * .045
    del lay, x
    if hook:
        t = T(hook)
        cut = np.array(sorted(hits) or [0.0])
        since = np.clip(t - cut[np.clip(np.searchsorted(cut, t, "right") - 1, 0, None)], 0, 9)
        u = np.clip(t / hook, 0, 1)
        push = (.86 + .14 * np.exp(-2.6 * since) * np.clip(since / .03, 0, 1)) * (.72 + .28 * u) * np.clip(t / .12, 0, 1) * ease((hook - .15 - t) / .75)
        for f, g in ((root / 2, 1.0), (root, .75), (root * 1.5, .5), (root * 2, .42), (root * 3, .22)):
            for tilt, w in ((1.9, 1 - .45 * u), (.85, .10 + .55 * u ** 1.5)):
                z = np.tile(choir(f, rng, tilt, 12.0), (1 + int(hook * S2) // 2 ** 19, 1))
                for c in range(2):
                    y[:len(t), c] += (np.interp(t * S2, np.arange(len(z)), z[:, c]) * push * w * g * .085).astype(np.float32)
        for a in hits:                                       # a deep, round push at every cut, without a click
            tt = T(1.1)
            add(y, a, np.sin(2 * np.pi * (root / 2 * tt + .9 * (1 - np.exp(-12 * tt)))) * np.exp(-4.2 * tt) * ease(tt / .03) * np.clip((1.1 - tt) / .3, 0, 1), .15)
    else:
        k = int(4.0 * SR)
        y[:k] *= ease(np.linspace(0, 1, k))[:, None].astype(np.float32)
    k = int(min(6.0, sec / 4) * SR)
    y[-k:] *= ease(np.linspace(1, 0, k))[:, None].astype(np.float32)
    return y


def room(y, seed=1, sec=3.4, wet=.15):
    rng = np.random.default_rng(seed)
    t = T(sec)
    out = []
    for c in range(2):
        h = noise(len(t), rng, 260, 5200) * np.exp(-1.9 * t)
        h /= np.sqrt(np.sum(h ** 2))
        out.append(y[:, c] + wet * fftconvolve(y[:, c], h)[:len(y)])
    return np.stack(out, 1)
