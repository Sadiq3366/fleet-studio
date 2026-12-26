"""The pictures of the challenge videos: themes, names, wrong answers that look alike, and the picture put into an arena."""
import colorsys
import io
import json
import os
import zipfile

import cv2
import numpy as np
from PIL import Image

ZIP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pictures.zip")
# theme: one of them, all of them, question on the screen
THEMES = {
    "animals": ("ANIMAL", "Animals", "WHICH ANIMAL?"), "ocean": ("SEA CREATURE", "Ocean Pictures", "WHAT IS IT?"), "birds and bugs": ("CREATURE", "Birds and Bugs", "WHAT IS IT?"),
    "fruits": ("FRUIT", "Fruits and Veggies", "WHICH ONE?"), "food": ("MEAL", "Foods", "WHICH FOOD?"), "sweets": ("DESSERT", "Sweets", "WHICH SWEET?"),
    "vehicles": ("VEHICLE", "Vehicles", "WHICH VEHICLE?"), "sports": ("SPORT", "Sports", "WHICH SPORT?"), "music and toys": ("TOY", "Toys and Instruments", "WHAT IS IT?"),
    "monsters": ("MONSTER", "Monsters", "WHO IS IT?"), "space and weather": ("PLANET", "Space Pictures", "WHAT IS IT?"), "plants": ("PLANT", "Plants", "WHICH PLANT?"),
    "places": ("PLACE", "Famous Places", "WHICH PLACE?"), "things": ("SECRET", "Everyday Things", "WHAT IS IT?"), "flags": ("FLAG", "Flags", "WHICH FLAG?"),
}
BACK = ["#12355b", "#0b6e4f", "#7a1f5c", "#f2c14e", "#e4572e", "#2e86ab", "#f4f1de", "#5b2a86", "#118ab2", "#ef476f", "#ffd166", "#264653", "#8ecae6", "#b5179e", "#80b918", "#ff8fab"]
_zip, _names, _pic = None, None, {}


def _open():
    global _zip, _names
    if _zip is None:
        _zip = zipfile.ZipFile(ZIP)
        _names = json.loads(_zip.read("names.json"))
    return _zip


def names(theme):
    _open()
    return {c: n for c, n in _names[theme]}


def picture(code):
    """RGBA, about 420 px (flags 640 px wide)"""
    if code not in _pic:
        if len(_pic) > 80:
            _pic.clear()
        _pic[code] = np.array(Image.open(io.BytesIO(_open().read(code + ".webp"))).convert("RGBA"))
    return _pic[code]


def is_flag(code):
    return len(code) == 2


def sign(code):
    """8 x 8 colours: to compare two pictures"""
    p = picture(code).astype(np.float32)
    a = p[..., 3:] / 255
    return cv2.resize(p[..., :3] * a + 255 * (1 - a), (8, 8), interpolation=cv2.INTER_AREA)


def wrong(code, theme, rng, hard=0.5):
    """two wrong answers; hard = 1: the two that look most like it"""
    s, all_ = sign(code), names(theme)
    c = sorted((float(np.abs(sign(k) - s).mean()), k) for k in all_ if k != code and all_[k].split()[-1] != all_[code].split()[-1])
    top = [k for _, k in c[:max(3, int(len(c) * (1.05 - hard)))]]
    return rng.sample(top, 2)


def rgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float)


def background(code, rng):
    """two shades of a colour that is far away from the colours of the picture"""
    p = picture(code)
    q = cv2.resize(p, (48, 48), interpolation=cv2.INTER_AREA).reshape(-1, 4)
    edge = q[q[:, 3] > 128][:, :3].astype(float)
    best = sorted(((-float(np.percentile(np.linalg.norm(edge - rgb(b), axis=1), 15)) + rng.random() * 25), b) for b in BACK)
    a = rgb(best[0][1])
    h, s, v = colorsys.rgb_to_hsv(*(a / 255))
    return a, np.array(colorsys.hsv_to_rgb(h, min(1, s * 1.05), v * .82 if v > .5 else min(1, v * 1.35))) * 255


def paint(code, arena, rng, K=1):
    """the picture as it fills this arena -> RGB image of its bounding box, K pixels a unit"""
    w, h = int(round((arena.x1 - arena.x0) * K)), int(round((arena.y1 - arena.y0) * K))
    p = picture(code)
    if is_flag(code):
        ph, pw = p.shape[:2]
        k = max(w / pw, h / ph)
        if arena.shape != "wide":                            # round arenas: show as much of the flag as possible
            k = max(h / ph, w / pw * .72) if w / pw * .72 * ph >= h or True else k
        im = cv2.resize(p[..., :3], (max(w, int(pw * k) + 1), max(h, int(ph * k) + 1)), interpolation=cv2.INTER_CUBIC)
        y, x = (im.shape[0] - h) // 2, (im.shape[1] - w) // 2
        return im[y:y + h, x:x + w].copy()
    a, b = background(code, rng)
    cx, cy = (arena.mid[0] - arena.x0) * K, (arena.mid[1] - arena.y0) * K
    yy, xx = np.mgrid[0:h, 0:w]
    kind = rng.choice(["rays", "rings", "stripes", "plain"])
    if kind == "rays":
        m = (np.floor((np.arctan2(yy - cy, xx - cx) + np.pi) / (2 * np.pi) * 24).astype(int) % 2) > 0
    elif kind == "rings":
        m = (np.hypot(yy - cy, xx - cx) // (72 * K)).astype(int) % 2 > 0
    elif kind == "stripes":
        m = ((xx + yy) // (88 * K)).astype(int) % 2 > 0
    else:
        m = yy > cy
    im = np.where(m[..., None], a, b).astype(np.float32)
    on = np.nonzero(p[..., 3] > 20)
    p = p[on[0].min():on[0].max() + 1, on[1].min():on[1].max() + 1]
    z = 1.62 * arena.R * K / np.hypot(*p.shape[:2]) * 1.14
    q = cv2.resize(p, (int(p.shape[1] * z), int(p.shape[0] * z)), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    y, x = int(cy - q.shape[0] / 2), int(cx - q.shape[1] / 2)
    y0, x0, y1, x1 = max(0, y), max(0, x), min(h, y + q.shape[0]), min(w, x + q.shape[1])
    q = q[y0 - y:y1 - y, x0 - x:x1 - x]
    al = q[..., 3:] / 255
    im[y0:y1, x0:x1] = im[y0:y1, x0:x1] * (1 - al) + q[..., :3] * al
    return np.clip(im, 0, 255).astype(np.uint8)


def colours(im, arena, pts, r, K=1):
    """the colour every ball gets: the picture where the ball lies"""
    s = max(1, int(r * K * .8)) | 1
    b = cv2.blur(im, (s, s))
    x = np.clip(np.rint((pts[:, 0] - arena.x0) * K).astype(int), 0, im.shape[1] - 1)
    y = np.clip(np.rint((pts[:, 1] - arena.y0) * K).astype(int), 0, im.shape[0] - 1)
    return np.maximum(b[y, x], 26)                           # black balls would be invisible on black


def icon(code, size):
    """RGBA square with the picture in the middle"""
    p = picture(code)
    k = size / max(p.shape[:2])
    q = cv2.resize(p, (max(1, int(p.shape[1] * k)), max(1, int(p.shape[0] * k))), interpolation=cv2.INTER_AREA)
    out = np.zeros((size, size, 4), np.uint8)
    y, x = (size - q.shape[0]) // 2, (size - q.shape[1]) // 2
    out[y:y + q.shape[0], x:x + q.shape[1]] = q
    return out
