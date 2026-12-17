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
        t, e = _env(int(SR * 1.1), 7)
        y = np.sin(2 * np.pi * f * t) * e + 0.35 * np.sin(2 * np.pi * f * 3.93 * t) * np.exp(-t * 26)
        y += 0.12 * np.sin(2 * np.pi * f * 9.2 * t) * np.exp(-t * 60)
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


class Melody:
    """Walks up and down an arpeggio of I-V-vi-IV in a random key/scale -> each bounce is the next note."""

    def __init__(self, rng):
        self.root = 57 + int(rng.integers(0, 12))
        self.scale = SCALES[rng.choice(list(SCALES))]
        self.inst = str(rng.choice(INSTRUMENTS))
        self.k = 0
        self.dir = 1
        self.pos = 0
        self.per_chord = int(rng.choice([4, 6, 8]))
        self.pattern = int(rng.integers(0, 3))

    def next(self):
        chord = CHORDS[(self.k // self.per_chord) % 4]
        i = self.k % self.per_chord
        if self.pattern == 0:                 # up the chord over two octaves
            step = i
        elif self.pattern == 1:               # up and down
            m = self.per_chord // 2
            step = i if i <= m else self.per_chord - i
        else:                                 # broken pattern
            step = (0, 2, 1, 3, 2, 4, 3, 5)[i % 8]
        note = self.root + chord[step % 3] + 12 * (step // 3)
        self.k += 1
        return note

    def level(self, x):
        """pitch from a 0..1 level (rising with progress) snapped to the scale."""
        steps = int(np.clip(x, 0, 1) * 15)
        o, d = divmod(steps, len(self.scale))
        return self.root + 12 * o + self.scale[d]


class Track:
    def __init__(self, rng):
        self.ev = []
        self.mel = Melody(rng)
        self.rng = rng

    def note(self, t, midi=None, gain=0.8, pan=0.0, inst=None):
        self.ev.append((t, "n", int(midi if midi is not None else self.mel.next()), gain, pan, inst or self.mel.inst))

    def fx(self, t, kind, gain=0.8, pan=0.0):
        self.ev.append((t, "s", kind, gain, pan, None))


def render(track, duration, fade_in=0.15, fade_out=0.5):
    n = int(duration * SR)
    out = np.zeros((n + SR * 3, 2), np.float32)
    ev = sorted(track.ev, key=lambda e: e[0])
    win, used, seed = -1, {}, 0
    for t, typ, what, gain, pan, inst in ev:
        if t >= duration:
            continue
        w = int(t / 0.03)
        if w != win:
            win, used = w, {"n": 0, "s": 0}
        lim = 3 if typ == "n" else 2
        if used[typ] >= lim:
            continue
        used[typ] += 1
        y = tone(inst, what) if typ == "n" else sfx(what, seed)
        seed += 1
        g = gain * (0.85 if used[typ] == 1 else 0.6)
        pan = max(-1.0, min(1.0, pan))
        l, r = math.cos((pan + 1) * math.pi / 4), math.sin((pan + 1) * math.pi / 4)
        o = int(t * SR)
        out[o:o + len(y), 0] += y * g * l
        out[o:o + len(y), 1] += y * g * r
    out = out[:n]
    # small room
    ir_n = int(SR * 0.7)
    tt = np.arange(ir_n) / SR
    rng = np.random.default_rng(3)
    ir = (rng.uniform(-1, 1, (ir_n, 2)) * np.exp(-tt * 7)[:, None]).astype(np.float32)
    ir /= np.abs(ir).sum(0, keepdims=True) ** 0.5 * 6
    if n > 0 and np.abs(out).max() > 0:
        wet = np.stack([fftconvolve(out[:, c], ir[:, c])[:n] for c in range(2)], 1)
        out = out + 0.35 * wet
        peak = np.percentile(np.abs(out), 99.9) + 1e-6
        out = np.tanh(out / peak * 1.1) * 0.7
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
