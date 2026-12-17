"""2D overlays drawn on the rendered 3D frames (host side, OpenCV + the sims text renderer).

marble: hook text, 3-2-1-GO countdown, live leaderboard with animated rows, progress bar, winner banner, podium.
space:  hook text, scene captions (name + fact line), fade in/out.
"""
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sims.draw import blit, text_image  # noqa: E402


def _panel(img, x0, y0, x1, y1, alpha=0.45, radius=14):
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(W, int(x1)), min(H, int(y1))
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1].astype(np.float32)
    mask = np.zeros(roi.shape[:2], np.uint8)
    r = min(radius, (x1 - x0) // 2, (y1 - y0) // 2)
    cv2.rectangle(mask, (r, 0), (x1 - x0 - r, y1 - y0), 255, -1)
    cv2.rectangle(mask, (0, r), (x1 - x0, y1 - y0 - r), 255, -1)
    for cx, cy in ((r, r), (x1 - x0 - r - 1, r), (r, y1 - y0 - r - 1), (x1 - x0 - r - 1, y1 - y0 - r - 1)):
        cv2.circle(mask, (cx, cy), r, 255, -1)
    a = (mask.astype(np.float32) / 255 * alpha)[..., None]
    img[y0:y1, x0:x1] = (roi * (1 - a)).astype(np.uint8)


def _text(img, markup, size, cx, cy, accent=(255, 214, 40), alpha=1.0, scale=1.0, maxw=1800, left=False):
    t = text_image(markup, int(size), maxw, accent)
    if scale != 1.0:
        t = cv2.resize(t, (max(1, int(t.shape[1] * scale)), max(1, int(t.shape[0] * scale))))
    x = int(cx) if left else int(cx - t.shape[1] / 2)
    blit(img, t, x, int(cy - t.shape[0] / 2), alpha=alpha)
    return t.shape[1]


def _bgr(rgb):
    """frames are composed in RGB order (like the sims renderer)"""
    return (int(rgb[0]), int(rgb[1]), int(rgb[2]))


def _hexs(rgb):
    return "#%02x%02x%02x" % tuple(int(c) for c in rgb)


def _pop(age, dur=0.25):
    k = min(1.0, age / dur)
    return 0.4 + 0.6 * k + 0.12 * math.sin(min(age, 0.5) / 0.5 * math.pi)


# ====================================================================== marble
class MarbleHUD:
    def __init__(self, sim, info, W, H, hook, race_no=None, accent=(255, 214, 40)):
        self.sim, self.info, self.W, self.H = sim, info, W, H
        self.k = H / 1080.0 if W >= H else W / 1080.0
        self.vertical = H > W
        self.hook = hook
        self.race_no = race_no
        self.accent = accent
        self.fps = sim["fps"]
        p = sim["params"]
        from marble_sim import COLORS
        self.names = p["names"]
        self.cols = [tuple(int(c * 255) for c in COLORS[n]) for n in self.names]
        # readable label colours (very dark marbles get a light label)
        self.label = [c if sum(c) > 160 else (200, 200, 210) for c in self.cols]
        n = len(self.names)
        self.rows_y = np.arange(n, dtype=float)               # animated row position per marble
        self.finish_t = np.asarray(sim["finish_t"], float)
        self.win = int(np.argmin(self.finish_t))
        self.t_win = float(self.finish_t[self.win])
        fin_s = sim["track"].finish_s
        self.prog = np.clip(np.asarray(sim["s"]) / fin_s, 0, 1)
        self.last = -1

    def seek(self, f0):
        """chunks start mid-race: replay the row animation so it matches the previous chunk exactly."""
        self.last = -1
        for f in range(max(0, f0 - 60), f0):
            self._rows(f)

    def _rows(self, f):
        order = self.sim["order"][min(f, len(self.sim["order"]) - 1)]
        target = np.empty(len(order))
        target[order] = np.arange(len(order))
        if self.last < 0 or f != self.last + 1:
            self.rows_y = target.copy()
        self.rows_y += (target - self.rows_y) * 0.25
        self.last = f

    def draw(self, img, f):
        k, W, H = self.k, self.W, self.H
        t = f / self.fps
        hold = self.sim["hold"] / self.fps
        self._rows(f)                                          # rows glide to their new rank

        # hook (first seconds)
        if t < hold + 3.0:
            a = min(1.0, t / 0.4) * min(1.0, (hold + 3.0 - t) / 0.5)
            y = (300 if self.vertical else 80) * k
            _text(img, self.hook, (86 if self.vertical else 70) * k, W / 2, y, self.accent, a, maxw=int(W * 0.9))
        # countdown
        if t < hold + 0.8:
            left = hold - t
            if left > 0:
                num = str(int(math.ceil(left / (hold / 3))))
                age = (hold - left) % (hold / 3)
                _text(img, "{#ffffff}" + num + "{}", 220 * k, W / 2, H * 0.5, self.accent, 1.0, _pop(age))
            else:
                age = -left
                _text(img, "*GO!*", 230 * k, W / 2, H * 0.5, (120, 255, 90), max(0.0, 1 - age / 0.8), _pop(age))
        # race label
        if self.race_no and not self.vertical:
            _text(img, f"RACE {self.race_no}  ·  {self.info.get('label', '')}", 30 * k, 40 * k, 40 * k,
                  alpha=0.85, left=True)
        self.leaderboard(img, f, t)
        self.progress(img, f)
        # winner banner + podium
        if t >= self.t_win:
            age = t - self.t_win
            nm, col = self.names[self.win], self.label[self.win]
            sz = (120 if self.vertical else 110) * k
            _text(img, "{" + _hexs(col) + "}" + nm.upper() + "{} WINS!", sz, W / 2, H * (0.42 if self.vertical else 0.36),
                  self.accent, min(1.0, age / 0.15), _pop(age), maxw=int(W * 0.95))
            if age > 1.2:
                done = np.argsort(self.finish_t)[:3]
                medals = ["1ST", "2ND", "3RD"]
                for j, i in enumerate(done):
                    if not np.isfinite(self.finish_t[i]) or self.finish_t[i] > t:
                        continue
                    a = min(1.0, (age - 1.2 - j * 0.25) / 0.3)
                    if a <= 0:
                        continue
                    y = H * (0.52 if self.vertical else 0.5) + j * 64 * k
                    _text(img, f"{medals[j]}  " + "{" + _hexs(self.label[i]) + "}" + self.names[i].upper() + "{}" +
                          f"  {self.finish_t[i] - hold:0.2f}s", 52 * k, W / 2, y, alpha=a)

    def leaderboard(self, img, f, t):
        k = self.k
        n = len(self.names)
        show = min(n, 6 if self.vertical else 10)
        rh = 44 * k
        x0 = 24 * k
        y0 = (520 if self.vertical else 90) * k
        w = 300 * k
        _panel(img, x0, y0 - 10 * k, x0 + w, y0 + show * rh + 6 * k, 0.42)
        for i in range(n):
            ry = self.rows_y[i]
            if ry > show - 0.5:
                continue
            y = y0 + ry * rh + rh / 2
            rank = int(round(ry)) + 1
            fin = np.isfinite(self.finish_t[i]) and self.finish_t[i] <= t
            _text(img, f"{rank}", 30 * k, x0 + 26 * k, y, alpha=0.95)
            cv2.circle(img, (int(x0 + 64 * k), int(y)), int(13 * k), _bgr(self.cols[i]), -1, cv2.LINE_AA)
            cv2.circle(img, (int(x0 + 64 * k), int(y)), int(13 * k), (235, 235, 235), max(1, int(2 * k)), cv2.LINE_AA)
            cv2.circle(img, (int(x0 + 60 * k), int(y - 4 * k)), max(1, int(4 * k)), (255, 255, 255), -1, cv2.LINE_AA)
            name = self.names[i].upper()
            _text(img, "{" + _hexs(self.label[i]) + "}" + name + "{}", 30 * k, x0 + 90 * k, y, alpha=0.97, left=True)
            if fin:
                _text(img, "{#7dff6a}FINISH{}", 22 * k, x0 + w - 52 * k, y, alpha=0.9)

    def progress(self, img, f):
        k, W, H = self.k, self.W, self.H
        p = self.prog[min(f, len(self.prog) - 1)]
        y = H - (160 if self.vertical else 46) * k
        xa, xb = W * 0.18, W * 0.82
        cv2.line(img, (int(xa), int(y)), (int(xb), int(y)), (30, 30, 30), int(10 * k), cv2.LINE_AA)
        cv2.line(img, (int(xa), int(y)), (int(xb), int(y)), (210, 210, 210), int(4 * k), cv2.LINE_AA)
        # checkered flag at the end
        for j in range(4):
            for i2 in range(3):
                c = (255, 255, 255) if (i2 + j) % 2 else (20, 20, 20)
                xx, yy = int(xb + 6 * k + i2 * 7 * k), int(y - 14 * k + j * 7 * k)
                cv2.rectangle(img, (xx, yy), (int(xx + 7 * k), int(yy + 7 * k)), c, -1)
        for i in np.argsort(p):                                   # leaders drawn last (on top)
            x = xa + (xb - xa) * p[i]
            cv2.circle(img, (int(x), int(y)), int(11 * k), _bgr(self.cols[i]), -1, cv2.LINE_AA)
            cv2.circle(img, (int(x), int(y)), int(11 * k), (240, 240, 240), max(1, int(2 * k)), cv2.LINE_AA)


# ====================================================================== space
def bloom(img, thr=170, gain=0.55):
    """two-scale glow from the bright parts + gentle vignette (cinematic grade for space scenes)."""
    H, W = img.shape[:2]
    f = img.astype(np.float32)
    bright = np.clip(f - thr, 0, None) * (255.0 / (255 - thr))
    acc = np.zeros_like(f)
    for div, sig, g in ((4, 6, 0.6), (16, 10, 0.8)):
        sm = cv2.resize(bright, (W // div, H // div), interpolation=cv2.INTER_AREA)
        sm = cv2.GaussianBlur(sm, (0, 0), sig)
        acc += cv2.resize(sm, (W, H), interpolation=cv2.INTER_LINEAR) * g
    out = f + acc * gain
    yy, xx = np.ogrid[:H, :W]
    v = 1.0 - 0.28 * (((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2) / 2
    out *= v[..., None]
    np.clip(out, 0, 255, out=out)
    img[:] = out.astype(np.uint8)


class SpaceHUD:
    def __init__(self, info, W, H, hook, accent=(120, 200, 255), bloom=True):
        self.bloom = bloom
        self.info, self.W, self.H, self.hook, self.accent = info, W, H, hook, accent
        self.k = H / 1080.0 if W >= H else W / 1080.0
        self.vertical = H > W
        self.fps = info["fps"]
        self.N = info["frames"]

    def draw(self, img, f):
        k, W, H = self.k, self.W, self.H
        t = f / self.fps
        T = self.N / self.fps
        if self.bloom:
            bloom(img)
        if self.hook and t < 4.5:
            a = min(1.0, t / 0.6) * min(1.0, (4.5 - t) / 0.6)
            _text(img, self.hook, (86 if self.vertical else 68) * k, W / 2, (300 if self.vertical else 84) * k,
                  self.accent, a, maxw=int(W * 0.9))
        for cap in self.info.get("captions", []):
            t0, t1 = cap["t0"], cap["t1"]
            if t0 <= t < t1:
                a = min(1.0, (t - t0) / 0.7) * min(1.0, (t1 - t) / 0.7)
                y = H - (420 if self.vertical else 150) * k
                x = W / 2 if self.vertical else 80 * k
                _text(img, cap["title"].upper(), (70 if self.vertical else 58) * k, x, y, self.accent, a,
                      left=not self.vertical, maxw=int(W * 0.9))
                if cap.get("sub"):
                    _text(img, "{#d8e4ff}" + cap["sub"] + "{}", (40 if self.vertical else 32) * k, x, y + 62 * k, alpha=a * 0.95,
                          left=not self.vertical, maxw=int(W * 0.85))
                if not self.vertical:
                    cv2.line(img, (int(x), int(y + 34 * k)), (int(x + 120 * k * min(1, (t - t0) / 0.8)), int(y + 34 * k)),
                             _bgr(self.accent), max(1, int(3 * k)), cv2.LINE_AA)
        # gentle fade in/out of every scene
        fade = min(1.0, t / 0.6, (T - t) / 0.6)
        if fade < 1:
            np.multiply(img, max(0.0, fade), out=img, casting="unsafe")
