"""Original, fully synthesized soundtracks for the 3D categories (no samples, no copyright).

marble: smooth generated music (electric piano, pads, round bass) with quiet glass taps, chimes on pegs, a soft glide
        on boosters, countdown and a finish chime. Nothing is made of noise, so there is no hiss.
space:  slow evolving pads + sub drone + shimmering stars, whooshes on scene changes, deep booms for black holes.
"""
import math
import os
import sys

import numpy as np
from scipy.signal import fftconvolve, lfilter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sims import audio as A  # noqa: E402

SR = A.SR


def _lp(x, fc):
    """one-pole low-pass"""
    a = math.exp(-2 * math.pi * fc / SR)
    return lfilter([1 - a], [1, -a], x)


def _hp(x, fc):
    return x - _lp(x, fc)


def _env(n, a, d):
    t = np.arange(n) / SR
    return np.minimum(1, t / max(a, 1e-4)) * np.exp(-t / max(d, 1e-4))


def _add(out, y, t, gain=1.0, pan=0.0):
    o = int(t * SR)
    if o >= len(out) or o < 0:
        return
    y = y[:len(out) - o]
    l, r = math.cos((pan + 1) * math.pi / 4), math.sin((pan + 1) * math.pi / 4)
    out[o:o + len(y), 0] += y * gain * l
    out[o:o + len(y), 1] += y * gain * r


def midi_hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


# ---------------------------------------------------------------- one-shots
def clack(rng, strength):
    """two glass marbles touching: short bright partials + click."""
    n = int(SR * 0.09)
    t = np.arange(n) / SR
    y = np.zeros(n)
    base = rng.uniform(2600, 4200)
    for ratio, g in ((1.0, 1.0), (2.32, 0.5), (3.9, 0.3), (5.4, 0.15)):
        y += g * np.sin(2 * np.pi * base * ratio * t + rng.uniform(0, 6)) * np.exp(-t * rng.uniform(60, 110))
    return _lp(y, 5200) * np.minimum(1, t / 0.0008) * (0.25 + 0.75 * strength)


def knock(rng, strength):
    n = int(SR * 0.12)
    t = np.arange(n) / SR
    y = np.sin(2 * np.pi * rng.uniform(180, 320) * t) * np.exp(-t * 45)
    return y * (0.3 + 0.7 * strength)


def chime(midi, strength):
    return A.tone("glass", int(midi)) * (0.4 + 0.6 * strength)


def beep(f, dur=0.16):
    n = int(SR * dur)
    t = np.arange(n) / SR
    return (np.sin(2 * np.pi * f * t) + 0.3 * np.sin(4 * np.pi * f * t)) * np.minimum(1, t / 0.005) * np.minimum(1, (dur - t) / 0.03)


def swoop(rng):
    """booster: a soft rising glide (tone, not noise)."""
    n = int(SR * 0.5)
    t = np.arange(n) / SR
    f = rng.uniform(280, 340) * 2 ** (t / t[-1] * 1.2)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * t / t[-1]) ** 2


# ---------------------------------------------------------------- music
def _kick(n=None):
    n = n or int(SR * 0.35)
    t = np.arange(n) / SR
    return np.sin(2 * np.pi * np.cumsum(45 + 110 * np.exp(-t * 30)) / SR) * np.exp(-t * 9)


def _saw(f, n, detune=0.0):
    t = np.arange(n) / SR
    y = 0
    for d in (-detune, 0, detune):
        ph = (t * f * (1 + d)) % 1.0
        y = y + (2 * ph - 1)
    return y / 3


def _keys(f, n):
    """soft electric piano: a few pure partials with a slow decay (no noise, no hard attack)."""
    t = np.arange(n) / SR
    y = np.sin(2 * np.pi * f * t + 0.6 * np.sin(2 * np.pi * f * t) * np.exp(-t * 3)) * np.exp(-t * 1.6)
    y += 0.18 * np.sin(2 * np.pi * 2 * f * t) * np.exp(-t * 3.5) + 0.05 * np.sin(2 * np.pi * 4 * f * t) * np.exp(-t * 7)
    return y * np.minimum(1, t / 0.012) * np.minimum(1, (n - np.arange(n)) / (0.06 * SR))


def _pad(f, n):
    """warm string-like pad: slightly detuned sines, slow swell."""
    t = np.arange(n) / SR
    y = sum(g * np.sin(2 * np.pi * f * h * (1 + d) * t) for h, g in ((1, 1.0), (2, 0.25), (3, 0.08)) for d in (-0.0015, 0.0015))
    return y / 2 * np.minimum(1, t / 0.9) * np.minimum(1, (n - np.arange(n)) / (1.1 * SR))


def race_music(duration, rng):
    """smooth, warm groove: electric piano chords, pads, round bass, soft kick and a gentle melody. Everything is
    made from clean tones - no hiss. Key, tempo, chords, rhythm and melody are different for every race."""
    n = int(duration * SR)
    out = np.zeros((n + SR * 6, 2))
    beat = 60 / float(rng.uniform(92, 106))
    root = 48 + int(rng.integers(-4, 6))
    progs = [[(0, 4, 7, 11), (9, 12, 16, 19), (5, 9, 12, 16), (7, 11, 14, 17)],            # Imaj7 vi7 IVmaj7 V7
             [(9, 12, 16, 19), (5, 9, 12, 16), (0, 4, 7, 11), (7, 11, 14, 16)],
             [(5, 9, 12, 16), (7, 11, 14, 16), (4, 7, 11, 14), (9, 12, 16, 19)],
             [(2, 5, 9, 12), (7, 11, 14, 17), (0, 4, 7, 11), (9, 12, 16, 19)]]
    chords = progs[int(rng.integers(len(progs)))]
    stabs = [(0.0, 1.5), (0.0, 2.5), (0.0, 1.5, 3.0), (0.0, 2.0)][int(rng.integers(4))]
    penta = [0, 2, 4, 7, 9, 12, 14, 16]
    motif = [(float(rng.choice([0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5])), int(rng.integers(0, 8))) for _ in range(5)]
    kick = _lp(_kick(int(SR * 0.3)), 180)
    bar, i = 4 * beat, 0
    while i * bar < duration:
        t0, ch = i * bar, chords[i % 4]
        for j, m in enumerate(ch):
            _add(out, _pad(midi_hz(root + 12 + m), int((bar + 1.0) * SR)), t0, 0.05, (j - 1.5) * 0.4)
            for s in stabs:
                _add(out, _keys(midi_hz(root + 12 + m), int(beat * 2.2 * SR)), t0 + s * beat + 0.008 * j, 0.1, (j - 1.5) * 0.25)
        for s, g in ((0.0, 1.0), (1.5, 0.6), (2.0, 0.85), (3.5, 0.5)):
            k = int(beat * 0.95 * SR)
            t = np.arange(k) / SR
            f = midi_hz(root - 12 + ch[0] % 12 + (12 if s == 3.5 else 0))
            y = (np.sin(2 * np.pi * f * t) + 0.2 * np.sin(4 * np.pi * f * t)) * np.minimum(1, t / 0.01) * np.exp(-t * 2.5)
            _add(out, y * np.minimum(1, (k - np.arange(k)) / (0.03 * SR)), t0 + s * beat, 0.24 * g)
        for s in (0, 2):
            _add(out, kick, t0 + s * beat, 0.3)
        if i % 4 != 3:                                       # melody rests every fourth bar
            for s, d in motif:
                d2 = (d + (i % 4)) % 8
                _add(out, A.tone("kalimba", root + 24 + penta[d2]), t0 + s * beat, 0.075, 0.3 if d % 2 else -0.3)
        i += 1
    out = out[:n]
    fi, fo = int(SR * 0.6), int(min(n / 3, SR * 2.5))
    out[:fi] *= np.linspace(0, 1, fi)[:, None]
    out[-fo:] *= np.linspace(1, 0, fo)[:, None]
    return out


def space_music(duration, rng):
    """slow pads (detuned saws through a moving low-pass), sub drone, sparkles."""
    n = int(duration * SR)
    out = np.zeros((n, 2))
    root = 38 + int(rng.integers(0, 10))
    prog = [[0, 7, 12, 16], [-3, 4, 9, 12], [-7, 0, 5, 9], [-5, 2, 7, 11]]
    if rng.random() < 0.5:
        prog = [[0, 7, 12, 15], [-4, 3, 8, 12], [-2, 5, 10, 14], [-5, 2, 7, 10]]        # minor, more mysterious
    seg = float(rng.uniform(7, 10))
    t = 0.0
    i = 0
    while t < duration:
        k = int(min(seg + 3.0, duration - t + 3.0) * SR)
        ch = prog[i % 4]
        y = np.zeros(k)
        for m in ch:
            y += _saw(midi_hz(root + 12 + m), k, 0.006)
        cut = 500 + 900 * (0.5 + 0.5 * np.sin(np.linspace(0, np.pi, k)))
        y = _lp(y, 1200) * 0.5 + _lp(y, 500) * 0.5
        env = np.minimum(1, np.arange(k) / SR / 2.5) * np.minimum(1, (k - np.arange(k)) / SR / 3.0)
        y *= env * (0.6 + 0.4 * cut / cut.max())
        _add(out, y, t, 0.11, -0.25 if i % 2 else 0.25)
        # sub drone
        sub = np.sin(2 * np.pi * midi_hz(root + ch[0] - 12) * np.arange(k) / SR) * env
        _add(out, sub, t, 0.09)
        t += seg
        i += 1
    # sparkles
    for _ in range(int(duration * 0.8)):
        tt = rng.uniform(0, duration)
        m = root + 36 + int(rng.choice([0, 3, 5, 7, 10, 12, 15]))
        _add(out, A.tone("bell", m) * 0.5, tt, 0.05, float(rng.uniform(-0.8, 0.8)))
    return out


def _master(out, reverb=0.35, room=1.2):
    n = len(out)
    ir_n = int(SR * room)
    tt = np.arange(ir_n) / SR
    rng = np.random.default_rng(5)
    ir = rng.uniform(-1, 1, (ir_n, 2)) * np.exp(-tt * 4.5 / room)[:, None]
    ir /= np.sqrt((ir ** 2).sum(0, keepdims=True)) * 3
    wet = np.stack([fftconvolve(out[:, c], ir[:, c])[:n] for c in range(2)], 1)
    out = out + reverb * wet
    peak = np.percentile(np.abs(out), 99.95) + 1e-6
    out = np.tanh(out / peak * 1.15) * 0.8
    fi = int(SR * 0.05)
    out[:fi] *= np.linspace(0, 1, fi)[:, None]
    fo = int(SR * 0.4)
    out[-fo:] *= np.linspace(1, 0, fo)[:, None]
    return out.astype(np.float32)


# ---------------------------------------------------------------- tracks
def marble_track(sim, seed, duration=None, music=True):
    rng = np.random.default_rng([seed, 99])
    fps = sim["fps"]
    N = sim["frames"]
    duration = duration or N / fps
    n = int(duration * SR)
    out = np.zeros((n + SR * 4, 2))
    hold = sim["hold"] / fps
    # countdown
    for j in range(3):
        _add(out, beep(523), hold * j / 3 + 0.05, 0.2)
    _add(out, beep(1046, 0.4), hold, 0.22)
    mel = A.Melody(rng)
    last = {}
    for t, kind, g, i, x in sim["events"]:
        if t >= duration:
            continue
        key = (kind, int(t / {"clack": 0.12, "rim": 0.2, "boost": 1.5}.get(kind, 0.1)))
        if last.get(key, 0) >= 1:                             # a pack of marbles must not become a rattle
            continue
        last[key] = last.get(key, 0) + 1
        pan = float(np.clip(rng.normal(0, 0.35), -0.8, 0.8))
        if kind == "clack":
            _add(out, clack(rng, g), t, 0.12, pan)
        elif kind == "rim":
            _add(out, knock(rng, g), t, 0.13, pan)
        elif kind == "peg":
            _add(out, chime(mel.next() + 12, g), t, 0.15, pan)
        elif kind == "boost":
            _add(out, swoop(rng), t, 0.12, pan)
        elif kind == "finish":
            if g >= 1.0:
                _add(out, A.sfx("win"), t, 0.4)
            else:
                _add(out, A.tone("marimba", 79), t, 0.14, pan)
    if music:
        mu = race_music(duration, rng)
        out[:n] += mu[:n]
    return _master(out[:n], 0.22, 0.9)


def space_track(info, seed, duration=None, music=True):
    rng = np.random.default_rng([seed, 77])
    fps = info["fps"]
    duration = duration or info["frames"] / fps
    n = int(duration * SR)
    out = np.zeros((n + SR * 4, 2))
    if music:
        out[:n] += space_music(duration, rng)[:n]
    for ev in info.get("sound", []):
        t, kind, g = ev[0], ev[1], ev[2]
        if t >= duration:
            continue
        if kind == "whoosh":
            y = A.sfx("whoosh", int(t * 7))
            y = np.interp(np.arange(len(y) * 3) / 3, np.arange(len(y)), y)       # 3x slower, deeper
            _add(out, _lp(_lp(y, 500), 700), t, 0.3 * g)
        elif kind == "boom":
            _add(out, A.sfx("boom", int(t)), t, 0.7 * g)
        elif kind == "rumble":
            k = int(SR * float(ev[3] if len(ev) > 3 else 6))
            y = _lp(rng.standard_normal(k), 90) * np.sin(np.linspace(0, np.pi, k)) * 6
            _add(out, y, t, 0.5 * g)
        elif kind == "chime":
            _add(out, A.tone("bell", int(ev[3] if len(ev) > 3 else 76)), t, 0.25 * g)
    return _master(out[:n], 0.45, 2.2)
