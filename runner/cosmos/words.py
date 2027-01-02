"""Words on the picture: always sharp, whatever the size of the video"""
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from cosmos import ray as R

FONT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Inter.woff2")
_F, _T = {}, {}


def font(size, weight=700):
    k = (size, weight)
    if k not in _F:
        f = ImageFont.truetype(FONT, size)
        try:
            f.set_variation_by_axes([32, weight] if len(f.get_variation_axes()) > 1 else [weight])
        except OSError:
            pass
        _F[k] = f
    return _F[k]


def text(txt, size, color=(255, 255, 255), weight=700):
    """-> colour x cover, cover (floats, with a soft shadow)"""
    size = max(6, int(size))
    k = (txt, size, color, weight)
    if k in _T:
        return _T[k]
    if len(_T) > 900:
        _T.clear()
    f, p = font(size, weight), size // 3 + 3
    l, t, r, b = f.getbbox(txt, anchor="ls")
    W, H = r - l + 2 * p, int(size * 1.25) + 2 * p
    m, s = Image.new("L", (W, H), 0), Image.new("L", (W, H), 0)
    ImageDraw.Draw(m).text((p - l, p + size), txt, 255, f, anchor="ls")
    ImageDraw.Draw(s).text((p - l, p + size), txt, 255, f, anchor="ls", stroke_width=max(1, size // 18))
    a = np.asarray(m, np.float32) / 255
    s = np.asarray(s.filter(ImageFilter.GaussianBlur(size * .09)), np.float32) / 255 * .72
    c = a + s * (1 - a)
    _T[k] = (a[..., None] * np.array(color, np.float32), c[..., None], p)
    return _T[k]


def put(im, t, cx, y, alpha=1.0, side=0):
    """side: 0 = in the middle of cx, -1 = cx is the left end, 1 = the right end. y = top of the letters"""
    a, c, p = t
    h, w = c.shape[:2]
    x, y = int(round(cx - (w / 2 if side == 0 else p if side < 0 else w - p))), int(round(y - p))
    x0, y0, x1, y1 = max(0, x), max(0, y), min(im.shape[1], x + w), min(im.shape[0], y + h)
    if x1 <= x0 or y1 <= y0 or alpha <= .01:
        return
    q, b = a[y0 - y:y1 - y, x0 - x:x1 - x], c[y0 - y:y1 - y, x0 - x:x1 - x]
    z = im[y0:y1, x0:x1]
    im[y0:y1, x0:x1] = np.clip(z * (1 - b * alpha) + q * alpha, 0, 255).astype(np.uint8)


def width(txt, size, weight=700):
    return font(max(6, int(size)), weight).getlength(txt)


UNIT = .037                                                  # height of the explanation in the corner


def draw(im, scene, f, F, first=False):
    """all words of one picture. im = RGB"""
    H, W = im.shape[:2]
    C, ac = R.camera(F["cam"]), tuple(scene.look["accent"])
    L = []
    for q in scene.labels(f):
        x, y, k = R.project(C, q["p"], W, H)
        s = min(q["size"] * k, H * .056, W * .085 if H > W else W)
        if q.get("low"):
            s = max(s, H * q["low"])
        if k <= 0 or s < H * .010 or not -W * .2 < x < W * 1.2:
            continue
        L.append((s, x, y, q))
    hud = scene.hud(f)
    sign = next((h for h in hud if h[0] == "unit" and h[4] and W > H and h[3] > 0), None)                      # names that leave the picture fade before they touch the explanation
    edge = .028 * W + max(width(sign[1], H * UNIT, 650), width(sign[2], H * UNIT * .8, 600)) if sign else 0
    boxes, bye = [], float(np.clip(((scene.frames - f) / 30 - 4.6) * 2, 0, 1)) if scene.learn else 1.0      # names under the worlds make room for the lesson
    for s, x, y, q in sorted(L, key=lambda v: -v[0]):
        thin = q.get("thin")                                 # like a museum sign: thin and white
        rows = [(q["name"], s, (255, 255, 255), 570 if thin else 750)]
        now = q.get("now", 0)
        if q.get("what"):                                    # small, under the name: what it is
            rows.append((q["what"], s * .52, (196, 206, 226), 540))
        if q["sub"]:
            rows.append((q["sub"], s * q.get("strong", .70), tuple(int(.52 * c + 122) for c in ac) if q.get("hot") else (240, 242, 247), 540 if thin else 650))
        if q["tag"]:
            rows.append((q["tag"], s * (.56 if "now" in q else .60), (236, 240, 248) if "now" in q else ac, 600))
        tall = sum(r[1] * 1.28 for r in rows)
        wide = max(width(r[0], r[1], r[3]) for r in rows)
        top = y if q.get("below") else y - tall
        a = q["a"] * min(1.0, (s / H - .010) / .006) * (min(1.0, max(0.0, (f / 30 - 2.1) * 3)) if scene.late else 1.0)
        a *= bye if q.get("below") else 1.0
        b = (x - wide / 2, top, x + wide / 2, top + tall)
        if any(b[0] < o[2] and b[2] > o[0] and b[1] < o[3] and b[3] > o[1] for o in boxes) and not q.get("below"):
            if s < H * .03 and not q.get("low"):             # small words never lie on other words
                continue
        boxes.append(b)
        if sign and top < H * (.036 + UNIT * 2.6):
            a *= 1 - sign[3] * (1 - float(np.clip((((x if sign[4] < 0 else W - x) - edge) / W - .03) / .07, 0, 1)))
        for t, z, c, w in rows:
            put(im, text(t, z, c, w), x, top, a * (now if t in (q.get("what"), q["tag"]) and "now" in q else 1.0))
            top += z * 1.28
    for h in hud:
        if h[0] == "note":
            put(im, text(h[1], H * .029, (208, 214, 226), 600), W * .5, H * .035)
        elif h[0] == "clock":
            put(im, text(h[1], H * .052, ac, 800), W * .965, H * .05, 1.0, 1)
        elif h[0] == "name":
            put(im, text(h[1], H * .066, (255, 255, 255), 800), W * .5, H * .79, h[3])
            put(im, text(h[2], H * .046, (226, 231, 240), 650), W * .5, H * .872, h[3])
        elif h[0] == "preview":                              # the best moments at the start: everybody sees that the video itself comes after them
            z = H * (.052 if W > H else .034)
            t = text("  ".join(h[1]), z, (255, 255, 255), 800)
            put(im, t, W * .5, H * (.030 if W > H else .075), h[2])
        elif h[0] == "unit":                                 # what the unit means: in the upper corner beside the thing, or under the picture
            z, top = H * (UNIT if W > H else .0195), W > H and h[4] != 0
            x, side = (W * .5, 0) if not top else (W * .028, -1) if h[4] < 0 else (W * .972, 1)
            y = H * (.036 if top else .885 if W > H else .825)
            put(im, text(h[1], z, (255, 255, 255), 650), x, y, h[3] * .96, side)
            if h[2]:
                put(im, text(h[2], z * .80, tuple(int(.52 * c + 122) for c in ac), 600), x, y + z * 1.34, h[3] * .95, side)
        elif h[0] == "zoom":
            put(im, text(h[1], H * .075, ac, 800), W * .5, H * .44, h[2])
        elif h[0] == "board":
            for i, (n, v, done, _) in enumerate(h[1]):
                y = H * (.055 + .040 * i)
                put(im, text(n, H * .026, ac if done else (235, 238, 245), 700), W * .03, y, 1.0, -1)
                put(im, text(v, H * .026, ac if done else (200, 206, 220), 600), W * .235, y, 1.0, 1)
    t = f / 30                                               # the question at the start of a chapter
    a = float(np.clip(t * 4, 0, 1) * np.clip((2.3 - t) * 3, 0, 1))
    if a > 0 and scene.title:
        z = H * .078
        while width(scene.title, z, 850) > W * .88:
            z *= .94
        put(im, text(scene.title, z, (255, 255, 255), 850), W * .5, H * (.80 - .02 * (1 - a)), a)
    left = (scene.frames - f) / 30                           # the lesson at the end of a chapter
    a = float(np.clip((4.7 - left) * 2, 0, 1) * np.clip((left - .25) * 3, 0, 1))
    if a > 0 and scene.learn:
        w, z = scene.learn.split(), H * (.066 if W > H else .036)
        rows = [scene.learn]
        if width(rows[0], z, 800) > W * .86:                 # two lines of about the same length
            i = min(range(1, len(w)), key=lambda i: abs(width(" ".join(w[:i]), z, 800) - width(" ".join(w[i:]), z, 800)))
            rows = [" ".join(w[:i]), " ".join(w[i:])]
        while max(width(r, z, 800) for r in rows) > W * .9:
            z *= .95
        y, h = H * (.90 if W > H else .80) - z * 1.25 * len(rows), z * 1.25 * len(rows)
        y0, y1 = int(y - H * .07), H if W > H else int(y + h + H * .07)
        k = np.clip(np.minimum(np.arange(y1 - y0) / (H * .07), 1 if W > H else np.arange(y1 - y0)[::-1] / (H * .07)), 0, 1) * .62 * a
        im[y0:y1] = (im[y0:y1] * (1 - k)[:, None, None]).astype(np.uint8)      # a soft dark band: easy to read on everything
        for r in rows:
            put(im, text(r, z, (255, 255, 255), 800), W * .5, y, a)
            y += z * 1.25
    return im
