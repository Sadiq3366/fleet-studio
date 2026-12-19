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
def _readable(c):
    """same hue, but light enough to read on the dark panel (Indigo, Ruby, Onyx ...)."""
    lum = 0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2]
    k = min(0.85, max(0.0, (135 - lum) / (255 - lum)))
    return tuple(int(x + (255 - x) * k) for x in c)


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
        self.label = [_readable(c) for c in self.cols]
        n = len(self.names)
        self.rows_y = np.arange(n, dtype=float)               # animated row position per marble
        self.finish_t = np.asarray(sim["finish_t"], float)
        self.win = int(np.argmin(self.finish_t))
        self.t_win = float(self.finish_t[self.win])
        fin_s = sim["track"].finish_s
        self.prog = np.clip(np.asarray(sim["s"]) / fin_s, 0, 1)
        self.last = -1
        self.tags = None
        # story moments, worked out from the whole race (same on every chunk machine)
        fps, order = self.fps, np.asarray(sim["order"])
        hold = sim["hold"]
        self.moments = []
        lead, since, last_pop = int(order[min(hold, len(order) - 1)][0]), hold, -1e9
        for f in range(hold + int(1.5 * fps), len(order)):
            ld = int(order[f][0])
            if ld != lead:
                lead, since = ld, f
            elif f - since == int(0.8 * fps) and f - last_pop > 3 * fps and f / fps < self.t_win - 1.5:
                self.moments.append((since, "{" + _hexs(self.label[ld]) + "}" + self.names[ld].upper() + "{} TAKES THE LEAD!"))
                last_pop = f
        lp = self.prog[np.arange(len(order)), order[:, 0]]
        fs = np.nonzero(lp > 0.85)[0]
        if len(fs) and fs[0] / fps < self.t_win - 2.0:
            f0 = int(fs[0])
            if all(abs(f0 - m[0]) > 2 * fps for m in self.moments):
                self.moments.append((f0, "{#ffd628}FINAL STRETCH!{}"))

    def set_scene(self, info):
        tg = info.get("tags")
        if tg:
            self.tags = np.asarray(tg, np.int32).reshape(len(tg), -1, 4)

    def thumb_bonus(self, f):
        """extra thumbnail score: several marbles clearly visible and big (thumb_crop then frames them)."""
        if self.tags is None or f >= len(self.tags) or f / self.fps > self.t_win + 1:
            return 0.0
        u, v, vis, rad = self.tags[f].T
        ok = (vis > 0) & (u > 60) & (u < 960) & (v > 60) & (v < 940)
        good = ok
        size = np.clip(rad[good] / 10000 * 2 / 0.09, 0, 1).sum()           # 9% of the width = full size
        return 10.0 * min(5, int(good.sum())) + 16.0 * min(4.0, float(size))

    def thumb_crop(self, img, f):
        """zoom in on the visible marbles and leave the top of the picture free for the headline."""
        if self.tags is None or f >= len(self.tags) or self.vertical:
            return img
        u, v, vis, rad = self.tags[f].T / np.array([[1000.0], [1000.0], [1.0], [10000.0]])
        ok = (vis > 0) & (u > 0.03) & (u < 0.97) & (v > 0.03) & (v < 0.97)
        if not ok.any():
            return img
        H, W = img.shape[:2]
        x0, x1 = (u[ok] - rad[ok]).min(), (u[ok] + rad[ok]).max()
        ry = rad[ok] * W / H
        y0, y1 = (1 - v[ok] - ry).min(), (1 - v[ok] + ry).max()
        k = float(np.clip(max((x1 - x0) / 0.8, (y1 - y0) / 0.6), 0.55, 1.0))     # part of the frame that is kept
        left = float(np.clip((x0 + x1) / 2 - 0.5 * k, 0, 1 - k))
        top = float(np.clip((y0 + y1) / 2 - 0.64 * k, 0, 1 - k))
        a, b = int(top * H), int(left * W)
        return img[a:a + int(k * H), b:b + int(k * W)]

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
        if t > hold and t < self.t_win + 1.0:
            self.name_tags(img, f)
        if not (self.vertical and t > self.t_win + 1.0):
            self.leaderboard(img, f, t)
        self.progress(img, f)
        for f0, txt in self.moments:                            # "AZURE TAKES THE LEAD!" / "FINAL STRETCH!"
            age = (f - f0) / self.fps
            if 0 <= age < 1.8:
                a = min(1.0, age / 0.15) * min(1.0, (1.8 - age) / 0.3)
                y = (420 if self.vertical else 150) * k
                _text(img, txt, (70 if self.vertical else 60) * k, W / 2, y, self.accent, a, _pop(age), maxw=int(W * 0.92))
        # winner banner + podium
        if t >= self.t_win:
            age = t - self.t_win
            nm, col = self.names[self.win], self.label[self.win]
            sz = (120 if self.vertical else 110) * k
            _text(img, "{" + _hexs(col) + "}" + nm.upper() + "{} WINS!", sz, W / 2, (300 if self.vertical else 130) * k,
                  self.accent, min(1.0, age / 0.15), _pop(age), maxw=int(W * 0.95))
            if age > 1.2:
                done = np.argsort(self.finish_t)[:3]
                medals = ["1ST", "2ND", "3RD"]
                px, py = (W / 2, 440 * k) if self.vertical else (W - 270 * k, H * 0.36)
                _panel(img, px - 240 * k, py - 44 * k, px + 240 * k, py + 2 * 64 * k + 44 * k,
                       0.55 * min(1.0, (age - 1.2) / 0.3), int(18 * k))
                for j, i in enumerate(done):
                    if not np.isfinite(self.finish_t[i]) or self.finish_t[i] > t:
                        continue
                    a = min(1.0, (age - 1.2 - j * 0.25) / 0.3)
                    if a <= 0:
                        continue
                    y = py + j * 64 * k
                    _text(img, f"{medals[j]}  " + "{" + _hexs(self.label[i]) + "}" + self.names[i].upper() + "{}" +
                          f"  {self.finish_t[i] - hold:0.2f}s", 48 * k, px, y, alpha=a)

    def name_tags(self, img, f):
        """name above every visible marble (leaders first, no overlaps), the leader marked in gold."""
        if self.tags is None or f >= len(self.tags):
            return
        k, W, H = self.k, self.W, self.H
        order = self.sim["order"][min(f, len(self.sim["order"]) - 1)]
        placed = []
        for rank, i in enumerate(order[:6 if not self.vertical else 4]):
            u, v, vis, rad = self.tags[f, i]
            if not vis or not (30 < u < 970 and 60 < v < 960):
                continue
            rpx = rad / 10000.0 * max(W, H)
            if rpx < 3 and rank > 0:
                continue
            x, y = u / 1000.0 * W, (1 - v / 1000.0) * H - rpx - 26 * k
            if not self.vertical and (x < 420 * k and y < (110 + 44 * min(10, len(self.names))) * k or
                                      (y < 210 * k and abs(x - W / 2) < 480 * k)):
                continue                                     # leaderboard and headlines stay readable
            if any(abs(x - px) < 110 * k and abs(y - py) < 40 * k for px, py in placed):
                continue
            placed.append((x, y))
            col = (255, 214, 40) if rank == 0 else self.label[i]
            txt = ("{#ffd628}1ST{} " if rank == 0 else f"{rank + 1} ") + "{" + _hexs(col) + "}" + self.names[i].upper() + "{}"
            tw = _text(img, txt, 30 * k, -10000, -10000)          # measure
            _panel(img, x - tw / 2 - 10 * k, y - 20 * k, x + tw / 2 + 10 * k, y + 20 * k, 0.55, int(12 * k))
            _text(img, txt, 30 * k, x, y)
            tip = int(y + 20 * k)
            cv2.fillConvexPoly(img, np.array([[int(x - 8 * k), tip], [int(x + 8 * k), tip], [int(x), int(tip + 10 * k)]]),
                               (255, 214, 40) if rank == 0 else (230, 230, 230), cv2.LINE_AA)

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
