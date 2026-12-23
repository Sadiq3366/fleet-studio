"""Sound of the professional scenes: ONLY soft plucks, and only when something touches, splits or breaks.

Each accepted contact plays the next note of a pentatonic melody. At most RATE notes a second; splits and breaks win over
plain touches, so the big moments are always heard exactly in sync. master() brings the mix to -14 LUFS without clipping.
"""
import bisect
import math
import re
import subprocess

import numpy as np

SR = 48000
RATE = 12
GAP = 1.0 / RATE
LUFS, PEAK_DB = -14.0, -1.5
PENTA = (0, 2, 4, 7, 9)
TUNES = [                                        # scale steps, 32 notes: question, answer, higher question, way home
    (0, 2, 4, 2, 5, 4, 2, 4, 1, 2, 4, 1, 2, 1, 0, 1, 2, 4, 5, 4, 7, 5, 4, 5, 4, 2, 5, 4, 2, 1, 2, 0),
    (4, 2, 0, 2, 4, 5, 4, 2, 5, 4, 2, 4, 1, 2, 1, 0, 4, 5, 7, 5, 9, 7, 5, 7, 5, 4, 2, 4, 2, 1, 0, 0),
    (0, 1, 2, 4, 2, 4, 5, 7, 5, 4, 5, 2, 4, 2, 1, 2, 4, 5, 7, 9, 7, 5, 7, 4, 5, 4, 2, 1, 2, 4, 1, 0),
]
_CACHE = {}


def pluck(midi):
    """soft nylon string: quiet overtones that die quickly, 4 ms attack, no click"""
    if midi not in _CACHE:
        f = 440 * 2 ** ((midi - 69) / 12)
        t = np.arange(int(SR * 0.9)) / SR
        y = sum(a * np.sin(2 * np.pi * f * h * t) * np.exp(-t * d) for h, a, d in
                ((1, 1, 5.5), (2, .34, 10), (3, .13, 17), (4, .05, 26)))
        y *= np.minimum(1, t / 0.004) * np.minimum(1, (t[-1] - t) / 0.08)
        _CACHE[midi] = (y / np.abs(y).max()).astype(np.float32)
    return _CACHE[midi]


class Notes:
    def __init__(self, rng):
        self.ev = []                             # (time, priority, gain, pan, lift)
        self.root = 57 + int(rng.integers(0, 6))
        self.tune = TUNES[int(rng.integers(len(TUNES)))]

    def hit(self, t, x=0.0, gain=0.6, lift=0.0, big=False):
        """x = position in the arena; lift 0..1 = how far the scene is (the melody climbs one octave); big = split / break"""
        self.ev.append((float(t), int(big), float(gain), float(np.clip(x / 400 * .6, -1, 1)), float(lift)))

    def chosen(self):
        taken, out = [], []
        for e in sorted(self.ev, key=lambda e: (-e[1], e[0])):
            i = bisect.bisect_left(taken, e[0])
            if (i and e[0] - taken[i - 1] < GAP) or (i < len(taken) and taken[i] - e[0] < GAP):
                continue
            taken.insert(i, e[0])
            out.append(e)
        return sorted(out)

    def render(self, seconds):
        n = int(round(seconds * SR))
        out = np.zeros((n + SR, 2), np.float32)
        ev = self.chosen()
        for k, (t, big, gain, pan, lift) in enumerate(ev):
            if t >= seconds:
                continue
            d = self.tune[k % 32]
            o, s = divmod(d, 5)
            m = self.root + 12 * o + PENTA[s] + (12 if lift > 0.6 else 0)
            g = gain * (1.0 if k % 4 == 0 else 0.82) * 2 ** (-(m - 66) / 36)
            y = pluck(m) * g
            if big:
                y = y + pluck(m - 12) * g * 0.45                       # a split or break is the same note with more body
            a = (pan + 1) * math.pi / 4
            p = int(t * SR)
            out[p:p + len(y), 0] += y * math.cos(a)
            out[p:p + len(y), 1] += y * math.sin(a)
        return out[:n], [e[0] for e in ev if e[0] < seconds]


def loudness(ffmpeg, path):
    """-> (integrated LUFS, true peak dBTP), measured by ffmpeg"""
    e = subprocess.run([ffmpeg, "-hide_banner", "-nostats", "-i", path, "-vn", "-af", "ebur128=peak=true", "-f", "null", "-"],
                       capture_output=True, text=True, errors="replace").stderr
    e = e[e.rindex("Summary:"):]
    return float(re.search(r"I:\s+(-?[\d.]+|-inf) LUFS", e)[1]), float(re.search(r"Peak:\s+(-?[\d.]+|-inf) dBFS", e)[1])


def write_wav(path, y):
    import wave
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(3)
        w.setframerate(SR)
        i = (np.clip(y, -1, 1) * 8388607).astype("<i4")
        w.writeframes(np.ascontiguousarray(i).view(np.uint8).reshape(-1, 4)[:, :3].tobytes())


def master(ffmpeg, y, path):
    """look-ahead limiter + gain, repeated until the file measures -14 LUFS"""
    from scipy.ndimage import maximum_filter1d, uniform_filter1d
    y = y / (np.abs(y).max() + 1e-9)
    ceil = 10 ** ((PEAK_DB - 0.4) / 20)
    g = 1.0
    for _ in range(7):
        z = y * g
        w = int(SR * 0.006)
        need = np.minimum(1.0, ceil / (maximum_filter1d(np.abs(z).max(1), 2 * w + 1) + 1e-9))
        z = z * uniform_filter1d(need, w)[:, None]                    # never above the ceiling, no distortion
        write_wav(path, z)
        i, tp = loudness(ffmpeg, path)
        if abs(i - LUFS) < 0.15:
            break
        g *= 10 ** ((LUFS - i) / 20)
    return i, tp
