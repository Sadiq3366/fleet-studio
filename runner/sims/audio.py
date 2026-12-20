"""Every bounce plays a note: synthesized instruments + sound effects (all generated here, no samples, no copyright).

A scene records events (time, kind, pitch, gain, pan); render() mixes them into a stereo track with a small room
reverb and a soft limiter. Thousands of hits are thinned so only a few notes sound per 30 ms.
"""
import math

import numpy as np
from scipy.signal import fftconvolve

SR = 44100
SCALES = {
    "major_penta": [0, 2, 4, 7, 9],
    "minor_penta": [0, 3, 5, 7, 10],
    "major": [0, 2, 4, 5, 7, 9, 11],
    "dorian": [0, 2, 3, 5, 7, 9, 10],
    "lydian": [0, 2, 4, 6, 7, 9, 11],
}
INSTRUMENTS = ["marimba", "bell", "pluck", "piano", "glass", "kalimba"]
CHORDS = [[0, 4, 7], [7, 11, 14], [9, 12, 16], [5, 9, 12]]          # I V vi IV (in semitones from the key)


def _env(n, decay, attack=0.002):
    t = np.arange(n) / SR
    e = np.exp(-t * decay)
    a = int(attack * SR)
    if a:
        e[:a] *= np.linspace(0, 1, a)
    return t, e


_CACHE = {}


def tone(inst, midi):
    key = (inst, int(midi))
    if key in _CACHE:
        return _CACHE[key]
    f = 440.0 * 2 ** ((midi - 69) / 12)
    if inst == "marimba":
        t, e = _env(int(SR * 1.2), 6.2, 0.003)
        y = np.sin(2 * np.pi * f * t) * e + 0.22 * np.sin(2 * np.pi * f * 3.93 * t) * np.exp(-t * 30)
        y += 0.25 * np.sin(np.pi * f * t) * np.exp(-t * 11)
    elif inst == "musicbox":
        t, e = _env(int(SR * 1.8), 3.6, 0.002)
        y = np.sin(2 * np.pi * f * t) * e + 0.28 * np.sin(2 * np.pi * f * 2.0 * t) * np.exp(-t * 6) + 0.10 * np.sin(2 * np.pi * f * 4.07 * t) * np.exp(-t * 16)
    elif inst == "bell":
        t, e = _env(int(SR * 2.4), 2.2)
        y = np.zeros_like(t)
        for p, a, d in ((1, 1, 2.2), (2.0, .55, 3.4), (2.76, .4, 4.8), (5.4, .22, 8), (8.93, .1, 12)):
            y += a * np.sin(2 * np.pi * f * p * t) * np.exp(-t * d)
    elif inst == "pluck":                                   # Karplus-Strong, one period at a time (vectorised)
        P = max(2, int(SR / f))
        n = int(SR * 1.4)
        rng = np.random.default_rng(int(midi))
        buf = rng.uniform(-1, 1, P)
        out = np.empty(n + P)
        k = 0
        while k < n:
            out[k:k + P] = buf
            buf = 0.996 * 0.5 * (buf + np.roll(buf, 1))
            k += P
        y = out[:n]
        y *= np.exp(-np.arange(n) / SR * 2.0)
    elif inst == "piano":
        t, e = _env(int(SR * 2.0), 2.6, 0.003)
        y = np.zeros_like(t)
        for h in range(1, 7):
            y += (1 / h ** 1.4) * np.sin(2 * np.pi * f * h * 1.0006 ** h * t) * np.exp(-t * (2.0 + h * 1.3))
    elif inst == "glass":
        t, e = _env(int(SR * 1.8), 2.8, 0.004)
        y = (np.sin(2 * np.pi * f * t) + 0.3 * np.sin(2 * np.pi * f * 2.01 * t) * np.exp(-t * 3)) * e
    else:                                                    # kalimba
        t, e = _env(int(SR * 1.3), 4.5, 0.001)
        y = (np.sin(2 * np.pi * f * t) + 0.5 * np.sin(2 * np.pi * f * 5.95 * t) * np.exp(-t * 30)) * e
    y = (y / (np.abs(y).max() + 1e-9)).astype(np.float32)
    _CACHE[key] = y
    return y


def _noise(n, seed):
    return np.random.default_rng(seed).uniform(-1, 1, n)


# frequency, decay, noise, noise decay
KNOCKS = {"tok": (410, 48, 0.35, 260), "wood": (640, 70, 0.5, 300), "clink": (2350, 34, 0.12, 400), "ding": (1480, 26, 0.10, 300),
          "thud": (150, 34, 0.7, 120), "blip": (720, 42, 0.0, 99)}


def sfx(kind, seed=0):
    key = ("sfx", kind, seed % 6)
    if key in _CACHE:
        return _CACHE[key]
    s = seed % 6
    if kind == "pop":
        n = int(SR * 0.12)
        t = np.arange(n) / SR
        f = 900 * np.exp(-t * 18) + 220
        y = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 35)
        y += 0.3 * _noise(n, s) * np.exp(-t * 90)
    elif kind == "crush":
        n = int(SR * 0.35)
        t = np.arange(n) / SR
        y = np.sin(2 * np.pi * (70 + 40 * np.exp(-t * 30)) * t) * np.exp(-t * 14)
        cr = _noise(n, s)
        cr = np.diff(cr, prepend=0) * np.exp(-t * 45)
        y = 0.8 * y + 0.6 * cr
    elif kind == "shatter":
        n = int(SR * 0.9)
        t = np.arange(n) / SR
        nz = np.diff(_noise(n, s), prepend=0)
        y = nz * np.exp(-t * 7) * 0.7
        rng = np.random.default_rng(s + 11)
        for _ in range(7):
            f = rng.uniform(2500, 6500)
            st = rng.uniform(0, 0.25)
            y += 0.25 * np.sin(2 * np.pi * f * t) * np.exp(-np.clip(t - st, 0, None) * 25) * (t > st)
    elif kind == "zap":
        n = int(SR * 0.25)
        t = np.arange(n) / SR
        f = 1600 * np.exp(-t * 12) + 150
        y = np.sign(np.sin(2 * np.pi * np.cumsum(f) / SR)) * np.exp(-t * 14) * 0.5
    elif kind == "boom":
        n = int(SR * 1.4)
        t = np.arange(n) / SR
        y = np.sin(2 * np.pi * (45 + 60 * np.exp(-t * 8)) * t) * np.exp(-t * 3.5)
        y += 0.4 * np.convolve(_noise(n, s), np.ones(30) / 30, "same") * np.exp(-t * 5)
    elif kind == "whoosh":
        n = int(SR * 0.6)
        t = np.arange(n) / SR
        nz = np.convolve(_noise(n, s), np.ones(12) / 12, "same")
        y = nz * np.sin(np.pi * t / t[-1]) ** 2
    elif kind in KNOCKS:                                     # short contact sounds of one ball
        f, d, nz, nd = KNOCKS[kind]
        n = int(SR * 0.16)
        t = np.arange(n) / SR
        f = f * (1 + 0.05 * (s - 2.5) / 2.5)
        y = np.sin(2 * np.pi * np.cumsum(f * (1 + 0.5 * np.exp(-t * 160))) / SR) * np.exp(-t * d)
        y += 0.4 * np.sin(2 * np.pi * f * 2.71 * t) * np.exp(-t * d * 1.8)
        y += nz * np.convolve(_noise(n, s), np.ones(5) / 5, "same") * np.exp(-t * nd)
        y[:60] *= np.linspace(0, 1, 60)
    elif kind == "snap":                                     # mousetrap
        n = int(SR * 0.14)
        t = np.arange(n) / SR
        y = _noise(n, s) * np.exp(-t * 120) + 0.8 * np.sin(2 * np.pi * 480 * t) * np.exp(-t * 60) + 0.4 * np.sin(2 * np.pi * 1730 * t) * np.exp(-t * 45)
    elif kind == "chomp":
        n = int(SR * 0.2)
        t = np.arange(n) / SR
        y = np.convolve(_noise(n, s), np.ones(9) / 9, "same") * (np.exp(-t * 50) + 0.8 * np.exp(-np.abs(t - 0.08) * 70)) * 2
        y += np.sin(2 * np.pi * (210 - 500 * t) * t) * np.exp(-t * 26)
    elif kind == "splash":
        n = int(SR * 0.9)
        t = np.arange(n) / SR
        y = np.convolve(_noise(n, s), np.ones(7) / 7, "same") * np.minimum(1, t * 30) * np.exp(-t * 5)
    elif kind == "sizzle":
        n = int(SR * 0.4)
        t = np.arange(n) / SR
        y = np.diff(_noise(n, s), prepend=0) * np.sin(np.pi * t / t[-1]) * (0.6 + 0.4 * np.sign(np.convolve(_noise(n, s + 9), np.ones(90), "same")))
        y *= 0.5
    elif kind == "beep":
        n = int(SR * 0.16)
        t = np.arange(n) / SR
        y = np.sin(2 * np.pi * 988 * t) * np.minimum(1, (t[-1] - t) * 60) * np.minimum(1, t * 200)
    elif kind == "glassbreak":
        n = int(SR * 0.6)
        t = np.arange(n) / SR
        rng = np.random.default_rng(s + 40)
        y = np.diff(_noise(n, s), prepend=0) * np.exp(-t * 22) * 0.6
        for _ in range(9):
            f, st = rng.uniform(1800, 5200), rng.uniform(0, 0.16)
            y += 0.2 * np.sin(2 * np.pi * f * t) * np.exp(-np.clip(t - st, 0, None) * 30) * (t > st)
    elif kind == "win":                                      # short major arpeggio
        parts = [tone("bell", m) for m in (72, 76, 79, 84)]
        n = int(SR * 0.12) * 3 + len(parts[-1])
        y = np.zeros(n)
        for k, p in enumerate(parts):
            o = int(SR * 0.12) * k
            y[o:o + len(p)] += p * (0.8 if k < 3 else 1.0)
    else:                                                    # tick
        n = int(SR * 0.03)
        t = np.arange(n) / SR
        y = np.sin(2 * np.pi * 2200 * t) * np.exp(-t * 200)
    y = (y / (np.abs(y).max() + 1e-9)).astype(np.float32)
    _CACHE[key] = y
    return y


# what the objects are made of: instrument of the note + the little knock you hear on contact
MATERIALS = {"rubber": ("marimba", "tok"), "wood": ("marimba", "wood"), "glass": ("musicbox", "clink"), "metal": ("bell", "ding"),
             "soft": ("kalimba", "thud"), "bubble": ("kalimba", "blip"), "stone": ("pluck", "thud")}


class Melody:
    """Every collision plays the next note. Only pentatonic notes in a warm range: any two of them sound good together."""

    LOW, HIGH = 55, 86

    def __init__(self, rng):
        self.root = 57 + int(rng.integers(0, 8))
        self.scale = SCALES[str(rng.choice(["major_penta", "major_penta", "minor_penta"]))]
        self.inst = str(rng.choice(["marimba", "kalimba", "musicbox"]))
        self.k = 0
        self.per_chord = int(rng.choice([6, 8, 12]))
        self.walk = [(0, 2, 4, 2, 5, 4, 7, 5), (0, 1, 2, 4, 5, 4, 2, 1), (4, 2, 5, 2, 7, 5, 4, 2), (0, 4, 2, 5, 4, 7, 5, 9)][int(rng.integers(4))]
        self.lift = [(0, 1, -1, 2), (0, -1, 1, 0), (0, 2, 1, -1)][int(rng.integers(3))]

    def degree(self, d):
        o, i = divmod(int(d), len(self.scale))
        m = self.root + 12 * o + self.scale[i]
        while m > self.HIGH:
            m -= 12
        while m < self.LOW:
            m += 12
        return m

    def next(self):
        d = self.walk[self.k % 8] + self.lift[(self.k // self.per_chord) % 4]
        self.k += 1
        return self.degree(d)

    def level(self, x):
        """0..1 progress -> rises over two octaves, with a small up-and-down so that it stays a melody."""
        self.k += 1
        return self.degree(int(np.clip(x, 0, 1) * 9) + (0, 2, 1, 3)[self.k % 4] - 1)


class Track:
    def __init__(self, rng):
        self.ev = []
        self.mel = Melody(rng)
        self.rng = rng
        self.knock = "tok"

    def material(self, name):
        self.mel.inst, self.knock = MATERIALS[name]

    def note(self, t, midi=None, gain=0.8, pan=0.0, inst=None):
        self.ev.append((t, "n", int(midi if midi is not None else self.mel.next()), gain, pan, inst or self.mel.inst))

    def tok(self, t, gain=0.5, pan=0.0):
        """a contact without a note (soft touch)"""
        self.ev.append((t, "k", self.knock, gain, pan, None))

    def fx(self, t, kind, gain=0.8, pan=0.0):
        self.ev.append((t, "s", kind, gain, pan, None))


def _room(out):
    """small warm room: early echoes + a dark tail"""
    n = len(out)
    m = int(SR * 1.1)
    tt = np.arange(m) / SR
    rng = np.random.default_rng(3)
    ir = rng.normal(0, 1, (m, 2)) * np.exp(-tt * 5.5)[:, None]
    f = np.fft.rfft(ir, axis=0)
    fr = np.fft.rfftfreq(m, 1 / SR)
    f *= (1 / (1 + (fr / 2600) ** 2) * (fr > 160))[:, None]
    ir = np.fft.irfft(f, m, axis=0)
    ir /= np.sqrt((ir ** 2).sum(0))
    wet = np.stack([fftconvolve(out[:, c], ir[:, c])[:n] for c in range(2)], 1)
    return out + 0.16 * wet.astype(np.float32)


def _level(out):
    """gentle compressor instead of distortion: crowded moments get quieter, single bounces stay clear"""
    h = int(SR * 0.02)
    n = len(out)
    k = n // h + 1
    p = np.pad((out ** 2).mean(1), (0, k * h - n)).reshape(k, h).mean(1)
    rms = np.sqrt(p) + 1e-6
    env = np.empty(k)
    e = 0.0
    for i, v in enumerate(rms):
        e = max(v, e * 0.93)
        env[i] = e
    thr = 0.10
    g = np.minimum(1.0, (thr / env) ** 0.62)
    g = np.convolve(np.pad(g, 2, mode="edge"), np.ones(5) / 5, "valid")
    out = out * np.interp(np.arange(n), (np.arange(k) + 0.5) * h, g)[:, None].astype(np.float32)
    peak = np.abs(out).max() + 1e-6
    out = out * min(3.0, 0.9 / np.percentile(np.abs(out).max(1), 99.97) if peak > 0 else 1)
    a = np.abs(out)
    return np.where(a > 0.75, np.sign(out) * (0.75 + 0.17 * np.tanh((a - 0.75) / 0.17)), out)     # only the rare highest peaks


def render(track, duration, fade_in=0.05, fade_out=0.5):
    n = int(duration * SR)
    out = np.zeros((n + SR * 3, 2), np.float32)
    ev = sorted(track.ev, key=lambda e: (e[0], -e[3]))
    last = {"n": (-1.0, 0.0), "k": (-1.0, 0.0), "s": (-1.0, 0.0)}
    gap = {"n": 0.062, "k": 0.03, "s": 0.04}
    seed, knock = 0, getattr(track, "knock", "tok")
    for t, typ, what, gain, pan, inst in ev:
        if t >= duration or gain < 0.02:
            continue
        pt, pg = last[typ]
        if t - pt < gap[typ] and not (gain > 1.6 * pg and t - pt > 0.012):   # a much harder hit may come closer
            continue
        last[typ] = (t, gain)
        pan = max(-1.0, min(1.0, pan))
        l, r = math.cos((pan + 1) * math.pi / 4), math.sin((pan + 1) * math.pi / 4)
        o = int(t * SR)
        seed += 1
        if typ == "n":
            g = gain * 0.62 * 2 ** (-(what - 70) / 30)                # high notes softer, like a real instrument
            parts = [(tone(inst, what), g), (sfx(knock, seed), gain * 0.30)]
        elif typ == "k":
            parts = [(sfx(what, seed), gain * 0.5)]
        else:
            parts = [(sfx(what, seed), gain * 0.8)]
        for y, g in parts:
            out[o:o + len(y), 0] += y * g * l
            out[o:o + len(y), 1] += y * g * r
    out = out[:n]
    if n > 0 and np.abs(out).max() > 0:
        out = _level(_room(out))
    fi, fo = int(fade_in * SR), int(fade_out * SR)
    if fi and n > fi:
        out[:fi] *= np.linspace(0, 1, fi)[:, None]
    if fo and n > fo:
        out[-fo:] *= np.linspace(1, 0, fo)[:, None]
    return out.astype(np.float32)


def write_wav(path, data):
    import wave
    pcm = (np.clip(data, -1, 1) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
