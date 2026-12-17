"""Original, fully synthesized soundtracks for the 3D categories (no samples, no copyright).

marble: rolling rumble that follows the marbles' speed, glass clacks on collisions, chimes on pegs, rim knocks,
        booster whooshes, countdown beeps, finish fanfare + crowd cheer, over an upbeat generated race loop.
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
    y += 0.4 * rng.standard_normal(n) * np.exp(-t * 900)
    return y * (0.25 + 0.75 * strength)


def knock(rng, strength):
    n = int(SR * 0.12)
    t = np.arange(n) / SR
    y = np.sin(2 * np.pi * rng.uniform(180, 320) * t) * np.exp(-t * 45) + 0.3 * _lp(rng.standard_normal(n), 2000) * np.exp(-t * 80)
    return y * (0.3 + 0.7 * strength)


def chime(midi, strength):
    return A.tone("glass", int(midi)) * (0.4 + 0.6 * strength)


def beep(f, dur=0.16):
    n = int(SR * dur)
    t = np.arange(n) / SR
    return (np.sin(2 * np.pi * f * t) + 0.3 * np.sin(4 * np.pi * f * t)) * np.minimum(1, t / 0.005) * np.minimum(1, (dur - t) / 0.03)


def cheer(rng, dur=3.5):
    """crowd: band-passed noise swell + many random claps."""
    n = int(SR * dur)
    t = np.arange(n) / SR
    env = np.minimum(1, t / 0.35) * np.exp(-np.clip(t - 1.0, 0, None) * 1.1)
    roar = _lp(_hp(rng.standard_normal(n), 400), 2600) * env * 0.5
    claps = np.zeros(n)
    m = int(SR * 0.012)
    for _ in range(int(140 * dur)):
        o = int(rng.uniform(0, 0.85) ** 1.6 * n)
        if o + m < n:
            claps[o:o + m] += _hp(rng.standard_normal(m), 900) * np.exp(-np.arange(m) / SR * 400) * rng.uniform(0.2, 0.6)
    return roar + claps * env


# ---------------------------------------------------------------- music
def _kick(n=None):
    n = n or int(SR * 0.35)
    t = np.arange(n) / SR
    return np.sin(2 * np.pi * np.cumsum(45 + 110 * np.exp(-t * 30)) / SR) * np.exp(-t * 9)


def _hat(rng, open_=False):
    n = int(SR * (0.14 if open_ else 0.04))
    t = np.arange(n) / SR
    return _hp(rng.standard_normal(n), 7000) * np.exp(-t * (25 if open_ else 110)) * 0.5


def _snare(rng):
    n = int(SR * 0.22)
    t = np.arange(n) / SR
    return (0.6 * _lp(_hp(rng.standard_normal(n), 1500), 8000) * np.exp(-t * 18) +
            0.4 * np.sin(2 * np.pi * 190 * t) * np.exp(-t * 25))


def _saw(f, n, detune=0.0):
    t = np.arange(n) / SR
    y = 0
    for d in (-detune, 0, detune):
        ph = (t * f * (1 + d)) % 1.0
        y = y + (2 * ph - 1)
    return y / 3


def race_music(duration, rng):
    """upbeat loop: kick/snare/hats, plucked bass, arpeggio over I-V-vi-IV (random key + tempo)."""
    n = int(duration * SR)
    out = np.zeros((n + SR * 2, 2))
    bpm = float(rng.uniform(112, 128))
    beat = 60 / bpm
    root = 45 + int(rng.integers(0, 10))
    chords = [[0, 4, 7], [7, 11, 14], [9, 12, 16], [5, 9, 12]]
    if rng.random() < 0.4:
        chords = [[9, 12, 16], [5, 9, 12], [0, 4, 7], [7, 11, 14]]                   # vi-IV-I-V
    kick, snare = _kick(), _snare(rng)
    t, b = 0.0, 0
    while t < duration:
        bar, pos = divmod(b, 4)
        ch = chords[bar % 4]
        _add(out, kick, t, 0.55)
        if pos in (1, 3):
            _add(out, snare, t, 0.3, 0.05)
        _add(out, _hat(rng), t + beat / 2, 0.22, 0.3)
        _add(out, _hat(rng, pos == 3), t, 0.12, -0.3)
        # bass (8ths)
        for h in range(2):
            m = root + ch[0] - 12 + (12 if (h == 1 and pos % 2) else 0)
            k = int(beat / 2 * SR)
            y = _lp(_saw(midi_hz(m), k, 0.003), 600) * _env(k, 0.004, 0.18)
            _add(out, y, t + h * beat / 2, 0.28)
        # arpeggio (16ths)
        for q in range(4):
            step = [0, 1, 2, 1, 2, 3, 2, 1][(pos * 4 + q) % 8]
            m = root + 24 + ch[step % 3] + 12 * (step // 3)
            k = int(beat / 4 * SR * 1.6)
            y = _lp(_saw(midi_hz(m), k, 0.004), 3500) * _env(k, 0.003, 0.09)
            _add(out, y, t + q * beat / 4, 0.07, 0.35 * (1 if q % 2 else -1))
        t += beat
        b += 1
    out = out[:n]
    fo = int(SR * 2.0)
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
        _add(out, beep(660), hold * j / 3 + 0.05, 0.35)
    _add(out, beep(1320, 0.4), hold, 0.4)
    # rolling rumble from the marbles' speeds
    pos = sim["pos"]
    v = np.linalg.norm(np.diff(pos, axis=0), axis=2) * fps          # frames-1 x marbles
    sp = np.r_[0, np.sqrt((v ** 2).mean(1))]
    sp_s = np.interp(np.arange(n) / SR, np.arange(N) / fps, sp)[:n]
    noise = rng.standard_normal(n)
    rum = _lp(_hp(noise, 60), 420) * 2.2 + _lp(_hp(noise, 900), 2500) * 0.25
    roll = rum * np.clip(sp_s / 6.0, 0, 1.2) ** 0.8
    out[:n, 0] += roll * 0.5
    out[:n, 1] += roll * 0.5
    mel = A.Melody(rng)
    last = {}
    for t, kind, g, i, x in sim["events"]:
        if t >= duration:
            continue
        key = (kind, int(t / 0.025))
        if last.get(key, 0) >= (3 if kind == "clack" else 2):
            continue
        last[key] = last.get(key, 0) + 1
        pan = float(np.clip(rng.normal(0, 0.35), -0.8, 0.8))
        if kind == "clack":
            _add(out, clack(rng, g), t, 0.35, pan)
        elif kind == "rim":
            _add(out, knock(rng, g), t, 0.4, pan)
        elif kind == "peg":
            _add(out, chime(mel.next() + 12, g), t, 0.32, pan)
        elif kind == "boost":
            _add(out, A.sfx("whoosh", int(t * 10)), t, 0.45, pan)
        elif kind == "finish":
            if g >= 1.0:
                _add(out, A.sfx("win"), t, 0.6)
                _add(out, cheer(rng, min(4.0, duration - t + 0.5)), t + 0.05, 0.55)
            else:
                _add(out, A.sfx("tick"), t, 0.3, pan)
    if music:
        mu = race_music(duration, rng)
        duck = np.ones(n)
        out[:n] += mu[:n] * 0.55 * duck[:, None]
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
            _add(out, _lp(y, 1500), t, 0.5 * g)
        elif kind == "boom":
            _add(out, A.sfx("boom", int(t)), t, 0.7 * g)
        elif kind == "rumble":
            k = int(SR * float(ev[3] if len(ev) > 3 else 6))
            y = _lp(rng.standard_normal(k), 90) * np.sin(np.linspace(0, np.pi, k)) * 6
            _add(out, y, t, 0.5 * g)
        elif kind == "chime":
            _add(out, A.tone("bell", int(ev[3] if len(ev) > 3 else 76)), t, 0.25 * g)
    return _master(out[:n], 0.45, 2.2)
