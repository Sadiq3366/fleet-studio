"""Dossier look for documentaries: every archive photo becomes a real print lying on ONE continuous dark desk.

  * prints drop in with a spring (scale settles, rotation settles, deep soft shadow, red pin)
  * typewriter labels on black tape type the person's name / the year, key by key
  * a red pen circles the face the first time a person appears
  * the camera glides from print to print over the desk (pull-back in the middle), or the old print
    slides aside while the new one lands, or the camera pushes into a detail of the same print
  * a new year gets a big date card (rolling year, hairlines, red full stop) before the photo
  * film grain, flicker, gate weave, dust, vignette, light-burn after film clips
  * synthesised sound effects on the exact frame: paper, keys, carriage ding, pen, whoosh, thump, projector

Pure Pillow + numpy frames piped into ffmpeg (no browser, no GPU) - runs on the free GitHub Actions runner.
The style idea (desk / prints / tape labels / red pen / gliding camera) follows the "Vintage Dossier" pack;
everything here is our own code, fonts are OFL (Courier Prime, Libre Baskerville).
"""
import collections
import math
import os
import random
import subprocess
import threading
import wave

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
FPS = 30
RED = (184, 38, 43)
TAPE = (14, 12, 10)
TAPE_TXT = (239, 230, 210)
TITLE = (239, 230, 210)
NO_WINDOW = 0x08000000 if os.name == "nt" else 0

# film look for every dossier frame (fast C filters in ffmpeg instead of numpy per pixel)
FILM_VF = ("noise=alls=7:allf=t+u,vignette=angle=0.64,"
           "eq=brightness='0.010*sin(2*PI*t*5.3)*sin(2*PI*t*1.7)':eval=frame")
# film clips inside a dossier documentary: warm, slightly faded archive colour
CLIP_GRADE = "eq=saturation=0.62:contrast=1.06:gamma=0.97,colorbalance=rs=0.05:gs=0.02:bs=-0.05:rm=0.04:bm=-0.04"


# ------------------------------------------------------------------ fonts (one set per thread: FreeType is not thread safe)
_TL = threading.local()


def _font(kind, size):
    cache = getattr(_TL, "fonts", None)
    if cache is None:
        cache = _TL.fonts = {}
    key = (kind, size)
    if key not in cache:
        if kind == "mono":
            paths = (os.path.join(HERE, "CourierPrime-Bold.ttf"), r"C:\Windows\Fonts\courbd.ttf",
                     "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf")
        else:
            paths = (os.path.join(HERE, "LibreBaskerville.ttf"), r"C:\Windows\Fonts\georgiab.ttf",
                     "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf")
        f = None
        for p in paths:
            if os.path.isfile(p):
                f = ImageFont.truetype(p, size)
                if p.endswith("LibreBaskerville.ttf"):
                    try:
                        f.set_variation_by_name("Bold")
                    except Exception:                    # noqa: BLE001
                        pass
                break
        cache[key] = f or ImageFont.load_default()
    return cache[key]


# ------------------------------------------------------------------ easing / motion
def _c01(x):
    return 0.0 if x < 0 else 1.0 if x > 1 else x


def ease_io(x):
    x = _c01(x)
    return 4 * x ** 3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2


def ease_out(x):
    return 1 - (1 - _c01(x)) ** 3


def spring(t, damping=15.0, stiffness=140.0, mass=0.9):
    """Damped spring 0 -> 1 (a little overshoot, like a print that lands and settles)."""
    if t <= 0:
        return 0.0
    w0 = math.sqrt(stiffness / mass)
    z = damping / (2 * math.sqrt(stiffness * mass))
    wd = w0 * math.sqrt(max(1e-6, 1 - z * z))
    return 1 - math.exp(-z * w0 * t) * (math.cos(wd * t) + z * w0 / wd * math.sin(wd * t))


def _T(x, y):
    return np.array([[1, 0, x], [0, 1, y], [0, 0, 1]], np.float64)


def _R(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float64)


def _S(k):
    return np.array([[k, 0, 0], [0, k, 0], [0, 0, 1]], np.float64)


def cam_at(keys, t):
    """Camera keys: dicts t,x,y,z,r (+ optional dip / roll for a glide: pull back and tilt in the middle)."""
    if t <= keys[0]["t"]:
        k = keys[0]
        return k["x"], k["y"], k["z"], k.get("r", 0.0)
    for a, b in zip(keys, keys[1:]):
        if t <= b["t"]:
            u = (t - a["t"]) / max(1e-6, b["t"] - a["t"])
            e = ease_io(u)
            x, y = a["x"] + (b["x"] - a["x"]) * e, a["y"] + (b["y"] - a["y"]) * e
            z = a["z"] + (b["z"] - a["z"]) * e
            r = a.get("r", 0.0) + (b.get("r", 0.0) - a.get("r", 0.0)) * e
            if b.get("dip"):
                z *= 1 - b["dip"] * math.sin(math.pi * _c01(u))
                r += b.get("roll", 0.0) * math.sin(math.pi * _c01(u))
            return x, y, z, r
    k = keys[-1]
    return k["x"], k["y"], k["z"], k.get("r", 0.0)


def cam_matrix(x, y, z, r, W, H):
    return _T(W / 2, H / 2) @ _R(r) @ _S(z) @ _T(-x, -y)


def premul(img):
    """PIL RGBA -> premultiplied RGBA numpy (no dark fringes when it is scaled/rotated)."""
    a = np.asarray(img.convert("RGBA"), np.uint16)
    out = np.empty(a.shape, np.uint8)
    out[..., :3] = (a[..., :3] * a[..., 3:4] + 127) // 255
    out[..., 3] = a[..., 3]
    return out


def blit(F, L, M, alpha=1.0):
    """Draws a premultiplied RGBA layer L onto the frame F (HxWx3 uint8, in place) with the affine matrix M
    (layer px -> screen px). OpenCV warps only the layer's screen box."""
    H, W = F.shape[:2]
    lh, lw = L.shape[:2]
    pts = M @ np.array([[0, lw, lw, 0], [0, 0, lh, lh], [1, 1, 1, 1]], np.float64)
    x0, x1 = max(0, int(math.floor(pts[0].min()))), min(W, int(math.ceil(pts[0].max())))
    y0, y1 = max(0, int(math.floor(pts[1].min()))), min(H, int(math.ceil(pts[1].max())))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return
    A = (_T(-x0, -y0) @ M)[:2]
    piece = cv2.warpAffine(L, A, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                           borderValue=(0, 0, 0, 0))
    if alpha < 0.999:
        piece = cv2.multiply(piece, np.full(4, alpha, np.float64))
    inv = 255 - piece[..., 3]
    keep = cv2.multiply(np.ascontiguousarray(F[y0:y1, x0:x1]), cv2.merge([inv, inv, inv]), scale=1 / 255.0)
    F[y0:y1, x0:x1] = cv2.add(keep, cv2.cvtColor(piece, cv2.COLOR_RGBA2RGB))


# ------------------------------------------------------------------ desk
def _fbm(rng, w, h, octaves=6, base=3):
    out, amp, tot = np.zeros((h, w), np.float32), 1.0, 0.0
    for o in range(octaves):
        n = base * 2 ** o
        g = rng.random((n + 1, int(n * w / h) + 2)).astype(np.float32)
        out += amp * np.asarray(Image.fromarray((g * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC), np.float32) / 255
        tot += amp
        amp *= 0.55
    out /= tot
    return (out - out.min()) / max(1e-6, out.max() - out.min())


class Desk:
    """Warm charcoal mottled desk, endless (seamless mirrored tile), stored at half resolution (it is soft anyway)."""
    SC = 0.5

    def __init__(self, seed=3, n=1024):
        rng = np.random.default_rng(seed)
        v = _fbm(rng, n, n) ** 1.25
        fine = _fbm(rng, n, n, octaves=3, base=48)
        v = np.clip(v * 0.85 + fine * 0.15, 0, 1)[..., None]
        dark, light = np.array((13, 10, 8), np.float32), np.array((56, 45, 35), np.float32)
        a = dark * (1 - v) + light * v
        a += rng.normal(0, 2.2, a.shape[:2])[..., None]
        a = np.concatenate([a, a[:, ::-1]], 1)
        a = np.concatenate([a, a[::-1]], 0)                  # mirrored 2x2 -> seamless when repeated
        self.tile = np.clip(a, 0, 255).astype(np.uint8)
        self.th, self.tw = self.tile.shape[:2]

    def render(self, M, W, H):
        inv = np.linalg.inv(M)
        c = inv @ np.array([[0, W, W, 0], [0, 0, H, H], [1, 1, 1, 1]], np.float64)
        sc = self.SC
        ix0, iy0 = int(math.floor(c[0].min() * sc)) - 2, int(math.floor(c[1].min() * sc)) - 2
        ix1, iy1 = int(math.ceil(c[0].max() * sc)) + 3, int(math.ceil(c[1].max() * sc)) + 3
        reg = self.tile.take(np.arange(iy0, iy1) % self.th, axis=0).take(np.arange(ix0, ix1) % self.tw, axis=1)
        A = (M @ _S(1 / sc) @ _T(ix0, iy0))[:2]
        return cv2.warpAffine(np.ascontiguousarray(reg), A, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


# ------------------------------------------------------------------ prints
def _tone(im, seed):
    """Archive print look: warm monochrome (old photos) or faded warm colour (colour photos), soft vignette, grain,
    a few faint scratches."""
    a = np.asarray(im.convert("RGB"), np.float32)
    colour = a.std(axis=2).mean() > 12
    g = a @ np.array([0.299, 0.587, 0.114], np.float32)
    lo, hi = np.percentile(g, 1), np.percentile(g, 99)
    g = np.clip((g - lo) / max(8.0, hi - lo), 0, 1)
    dark, mid, light = (np.array(c, np.float32) for c in ((22, 17, 12), (134, 112, 86), (243, 233, 212)))
    mono = np.where((g < 0.5)[..., None], dark + (mid - dark) * (g * 2)[..., None],
                    mid + (light - mid) * (g * 2 - 1).clip(0, 1)[..., None])
    if colour:
        faded = a * 0.82 + np.array((26, 16, 4), np.float32)
        out = faded * 0.62 + mono * 0.38
    else:
        out = mono
    h, w = g.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r2 = ((xx / w - 0.5) ** 2 + (yy / h - 0.5) ** 2) * 2
    out *= (1 - 0.30 * r2)[..., None]
    rng = np.random.default_rng(seed)
    out += rng.normal(0, 5.0, (h, w))[..., None]
    for _ in range(rng.integers(1, 4)):                     # faint vertical scratches
        x = int(rng.integers(0, w))
        out[:, x:x + 1] = out[:, x:x + 1] * 0.75 + 255 * 0.25 * rng.random()
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def _pin(d, x, y, r):
    d.ellipse([x - r + r * 0.4, y - r + r * 0.7, x + r + r * 0.4, y + r + r * 0.7], fill=(0, 0, 0, 120))
    for k in range(r, 0, -1):                               # simple radial shading
        f = k / r
        col = (int(90 + 134 * (1 - f) ** 0.6), int(15 + 70 * (1 - f) ** 1.5), int(18 + 60 * (1 - f) ** 1.5), 255)
        d.ellipse([x - k - (1 - f) * r * 0.25, y - k - (1 - f) * r * 0.25, x + k - (1 - f) * r * 0.25,
                   y + k - (1 - f) * r * 0.25], fill=col)


def make_print(path, w, seed):
    """Photo -> print canvas (RGBA with shadow + cream border + pin). Returns (canvas, meta)."""
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    h = max(8, round(w * im.height / im.width))
    photo = _tone(im.resize((w, h), Image.LANCZOS), seed)
    b = max(6, round(w * 0.045))
    PW, PH = w + 2 * b, h + b + round(b * 1.35)
    pad = round(max(PW, PH) * 0.09)
    cv = Image.new("RGBA", (PW + 2 * pad, PH + 2 * pad), (0, 0, 0, 0))
    sh = Image.new("L", cv.size, 0)
    ImageDraw.Draw(sh).rectangle([pad + PW * 0.012, pad + PW * 0.026, pad + PW * 1.012, pad + PH + PW * 0.026], fill=170)
    sh = sh.filter(ImageFilter.GaussianBlur(max(4, PW * 0.018)))
    cv.putalpha(sh)
    rng = np.random.default_rng(seed + 7)
    paper = np.ones((PH, PW, 3), np.float32) * np.array((231, 221, 198), np.float32)
    paper += rng.normal(0, 3.5, (PH, PW))[..., None]
    yy, xx = np.mgrid[0:PH, 0:PW].astype(np.float32)
    edge = np.minimum(np.minimum(xx, PW - 1 - xx), np.minimum(yy, PH - 1 - yy))
    paper *= (1 - 0.16 * np.exp(-edge / max(2.0, b * 0.35)))[..., None]   # aged edges
    cv.alpha_composite(Image.fromarray(np.clip(paper, 0, 255).astype(np.uint8)).convert("RGBA"), (pad, pad))
    cv.paste(photo, (pad + b, pad + b))
    _pin(ImageDraw.Draw(cv), pad + PW / 2 + rng.uniform(-PW * 0.08, PW * 0.08), pad + b * 0.55, max(7, round(PW * 0.0095)))
    face = None
    try:
        import render
        small = photo.copy()
        small.thumbnail((640, 640))
        f = render._face(small)
        if f:
            k = photo.width / small.width
            face = (pad + b + f[0] * k, pad + b + f[1] * k, f[2] * k, f[3] * k)
    except Exception:                                    # noqa: BLE001
        face = None
    return cv, {"photo": (pad + b, pad + b, w, h), "face": face, "anchor": (pad + PW / 2, pad + PH / 2)}


def _wobbly(cx, cy, rx, ry, seed, n=90, turns=1.1):
    rng = random.Random(seed)
    ph = [rng.uniform(0, 6.28) for _ in range(3)]
    a0 = rng.uniform(0, 6.28)
    pts = []
    for i in range(n + 1):
        u = i / n
        a = a0 + u * turns * 2 * math.pi
        k = 1 + 0.045 * math.sin(3 * a + ph[0]) + 0.03 * math.sin(5 * a + ph[1]) + 0.05 * u
        pts.append((cx + rx * k * math.cos(a), cy + ry * k * math.sin(a)))
    return pts


def _label(d, x, y, text, size, shown, bar, cursor, red=False):
    f = _font("mono", size)
    tw = d.textlength(text, font=f)
    pad = size * 0.38
    bw = (tw + 2 * pad) * bar
    if bw > 2:
        d.rectangle([x, y, x + bw, y + size * 1.42], fill=RED if red else TAPE)
    if shown or cursor:
        d.text((x + pad, y + size * 0.16), text[:shown] + ("_" if cursor else ""), font=f, fill=TAPE_TXT)
    return size * 1.42


class Prints:
    """Shared cache of print canvases (base and fully decorated), safe for the parallel scene renders."""

    def __init__(self, keep=10):
        self.lock, self.base, self.final, self.keep = threading.Lock(), collections.OrderedDict(), {}, keep

    def get_base(self, it):
        key = (it["img"], it["w"], it["seed"])
        with self.lock:
            if key in self.base:
                self.base.move_to_end(key)
                return self.base[key]
        cv, meta = make_print(it["img"], it["w"], it["seed"])
        val = (cv, meta, premul(cv))
        with self.lock:
            self.base[key] = val
            while len(self.base) > self.keep:
                old = self.base.popitem(last=False)[0]
                for k in [k for k in self.final if k[0] == old]:
                    del self.final[k]
        return val

    def canvas(self, it, t):
        """Print canvas (premultiplied RGBA array) at local time t (labels typing, pen drawing)."""
        base, meta, base_pm = self.get_base(it)
        labels, pen = it.get("labels") or [], it.get("pen")
        if pen and not meta["face"]:
            pen = None
        done_t = max([lb["t"] + len(lb["text"]) / lb["cps"] + 0.6 for lb in labels] + ([pen["t"] + pen["dur"]] if pen else []) + [-1e9])
        if not labels and not pen:
            return base_pm, meta
        fkey = ((it["img"], it["w"], it["seed"]), tuple(lb["text"] for lb in labels), bool(pen))
        if t >= done_t:
            with self.lock:
                c = self.final.get(fkey)
            if c is not None:
                return c, meta
        cv = base.copy()
        d = ImageDraw.Draw(cv)
        px, py, pw, ph = meta["photo"]
        if pen and meta["face"] and t >= pen["t"]:
            fx, fy, fw, fh = meta["face"]
            rx, ry = min(fw * 0.74, pw * 0.45), min(fh * 0.74, ph * 0.45)
            cx = min(max(fx + fw / 2, px + rx * 1.1), px + pw - rx * 1.1)    # stays inside the photo
            cy = min(max(fy + fh / 2, py + ry * 1.1), py + ph - ry * 1.1)
            pts = _wobbly(cx, cy, rx, ry, it["seed"])
            n = max(2, int(len(pts) * _c01((t - pen["t"]) / pen["dur"])))
            d.line(pts[:n], fill=RED + (235,), width=max(4, round(pw * 0.0055)), joint="curve")
        y = py + ph * 0.05
        for lb in labels:
            lt = t - lb["t"]
            if lt < 0:
                break
            shown = min(len(lb["text"]), int(lt * lb["cps"]))
            cursor = shown < len(lb["text"]) or (int(lt * 2.4) % 2 == 0 and lt < len(lb["text"]) / lb["cps"] + 0.6)
            y += _label(d, px + pw * 0.035, y, lb["text"], lb["size"], shown, ease_out(lt / 0.14), cursor,
                        lb.get("red", False)) + lb["size"] * 0.3
        pm = premul(cv)
        if t >= done_t:
            with self.lock:
                self.final[fkey] = pm
        return pm, meta


# ------------------------------------------------------------------ date card
def card_layer(cd, t, W, H):
    size = round(min(W, H) * 0.176)
    cw, ch = int(size * 4.4), int(size * 2.0)
    L = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    d = ImageDraw.Draw(L)
    p = ease_out(t / 0.45)
    for yy in (ch * 0.10, ch * 0.93):
        d.line([(cw / 2 - cw * 0.46 * p, yy), (cw / 2 + cw * 0.46 * p, yy)], fill=TITLE + (150,), width=2)
    if cd.get("small"):
        f = _font("mono", max(18, size // 5))
        n = min(len(cd["small"]), int(max(0.0, t - 0.05) * 16))
        tw = d.textlength(cd["small"], font=f)
        d.text((cw / 2 - tw / 2, ch * 0.13), cd["small"][:n], font=f, fill=TITLE)
    if t >= 0.08:
        u = ease_out((t - 0.1) / 0.62)
        v = int(round(cd["from"] + (cd["to"] - cd["from"]) * u))
        f = _font("serif", size)
        txt = str(v)
        tw = d.textlength(txt, font=f)
        dot = d.textlength(".", font=f)
        x, y = cw / 2 - (tw + dot) / 2, ch * 0.30
        d.text((x + 6, y + 8), txt, font=f, fill=(0, 0, 0, 140))
        d.text((x, y), txt, font=f, fill=TITLE + (int(255 * _c01((t - 0.08) / 0.12)),))
        if t >= 0.74:
            d.text((x + tw, y), ".", font=f, fill=RED + (255,))
    return L


# ------------------------------------------------------------------ the plan (sequential: continuity between scenes)
def _probe_size(path):
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            return im.width, im.height
    except Exception:                                    # noqa: BLE001
        return None


def prepare(scenes, per, info, aspect, seed, log=print):
    """Decides, for every scene, how the desk moves. Adds s['dz'] and returns the sound effect events
    [(seconds, name, gain_db)]. Photos are downloaded here (they are needed for the sizes)."""
    import broll
    W, H = (1920, 1080) if aspect == "16:9" else (1080, 1920)
    rng = random.Random(seed)
    D = max(W, H) * 1.3                                    # travel distance between prints
    subject = (info or {}).get("subject") or ""
    sfx, chain = [], []                                   # chain = prints lying on the desk near the camera
    cam = {"x": 0.0, "y": 0.0, "z": 1.0, "r": 0.0}
    last_name, last_year, last_card_t, last_card_year, hist = None, None, -99.0, None, []
    circled = set()
    after_clip = False
    total = scenes[-1]["end"] if scenes else 0

    def free_spot(src):
        for _ in range(24):
            ang = math.radians(rng.choice([rng.uniform(-38, 38), rng.uniform(142, 218)]) if rng.random() < 0.25
                               else rng.uniform(-38, 38))
            x, y = src[0] + D * math.cos(ang), src[1] + D * math.sin(ang) * 0.8
            if all(math.hypot(x - c["pos"][0], y - c["pos"][1]) > D * 0.8 for c in chain):
                return x, y
        return src[0] + D, src[1]

    def typing(t0, text, cps, start):
        for k, ch in enumerate(text):
            if ch != " ":
                sfx.append((start + t0 + k / cps, f"key{rng.randint(0, 3)}", -25 + rng.uniform(-2, 2)))

    for i, s in enumerate(scenes):
        d = s["end"] - s["start"]
        p = per[i] if per and i < len(per) and isinstance(per[i], dict) else {}
        img = None
        if not s.get("clip") and s.get("image"):
            if broll._fetch_image(s, os.path.join(os.environ.get("FLEET_WORK") or ".", "seg_dl", "x")):
                img = s["image_file"]
            else:
                for u in s.get("backup_images") or []:
                    t = {"image": u}
                    if broll._fetch_image(t, os.path.join(os.environ.get("FLEET_WORK") or ".", "seg_dl", "x")):
                        img = t["image_file"]
                        break
        if s.get("clip") or not img or not _probe_size(img):
            s["dz"] = {"kind": "clip" if s.get("clip") else "empty", "flash": True}
            if s.get("clip"):
                sfx.append((s["start"] - 0.05, "whoosh", -24))
                chain, after_clip = [], True
            continue
        iw, ih = _probe_size(img)
        who = (p.get("who") or "").strip()
        name = subject if who.lower() == "subject" else ("" if who.lower() in ("", "none", "nobody") else who)
        year = p.get("year")
        same = bool(chain) and chain[-1]["img"] == img
        card = (bool(year) and year != last_card_year and d >= 4.2 and s["start"] - last_card_t >= 18 and not same)

        # print size: fills ~72 % of the screen at zoom 1
        bw, bh = W * (0.70 if W > H else 0.80), H * (0.62 if W > H else 0.40)
        w = int(min(bw, bh * iw / ih / 1.06))
        it = {"img": img, "w": w, "seed": seed * 1000 + i, "labels": [], "pen": None}

        if same:
            mode = "detail"
        elif card:
            mode = "card"
        elif not chain:
            mode = "drop"
        else:
            opts = ["glide", "aside"]
            if hist and hist[-1] == "aside":
                opts = ["glide"]
            elif len(hist) >= 2 and hist[-1] == hist[-2]:
                opts = [o for o in opts if o != hist[-1]] or opts
            mode = rng.choices(opts, weights=[0.58, 0.42][:len(opts)])[0]
        hist.append(mode)

        keys = [dict(cam, t=0.0)]
        items, card_d = [], None
        t_land = 0.0
        if mode == "detail":
            cur = chain[-1]
            meta_face = None
            try:
                _, meta, _ = PRINTS.get_base(cur)
                meta_face = meta["face"]
                ax, ay = meta["anchor"]
            except Exception:                            # noqa: BLE001
                ax = ay = 0
            if meta_face:
                fx, fy, fw, fh = meta_face
                lx, ly = fx + fw / 2 - ax, fy + fh / 2 - ay
            else:
                lx, ly = rng.uniform(-0.2, 0.2) * cur["w"], rng.uniform(-0.15, 0.15) * cur["w"] * 0.6
            R = _R(cur["rot"])
            tx, ty = (R @ np.array([lx, ly, 1.0]))[:2] + np.array(cur["pos"])
            keys.append({"t": min(1.1, d * 0.4), "x": tx, "y": ty, "z": 1.38, "r": cam["r"] * 0.5})
            keys.append({"t": d, "x": tx + rng.uniform(-20, 20), "y": ty + rng.uniform(-14, 14), "z": 1.46, "r": 0.0})
            if name and name not in circled and meta_face:
                cur["pen"] = {"t": -99, "dur": 0.5}       # (stays drawn in later scenes)
                it_pen = {"t": min(0.9, d * 0.35), "dur": 0.5}
                sfx.append((s["start"] + it_pen["t"], "pen", -22))
                circled.add(name)
                items = [dict(c, keys=[{"t": 0, "x": c["pos"][0], "y": c["pos"][1], "s": c.get("s", 1.0), "r": c["rot"]}])
                         for c in chain[:-1]]
                items.append(dict(cur, pen=it_pen, keys=[{"t": 0, "x": cur["pos"][0], "y": cur["pos"][1], "s": 1.0, "r": cur["rot"]}]))
            else:
                items = [dict(c, keys=[{"t": 0, "x": c["pos"][0], "y": c["pos"][1], "s": c.get("s", 1.0), "r": c["rot"]}])
                         for c in chain]
            s["dz"] = {"kind": "desk", "cam": keys, "items": items, "card": None, "flash": False}
            cam = {k: keys[-1][k] for k in ("x", "y", "z", "r")}
            continue

        src = (cam["x"], cam["y"])
        if mode == "card":
            cpos = free_spot(src) if chain else src
            g1 = 0.65 if chain else 0.0
            if chain:
                keys.append({"t": g1, "x": cpos[0], "y": cpos[1], "z": 1.0, "r": 0.0, "dip": 0.24, "roll": rng.choice([-1.5, 1.5])})
                sfx.append((s["start"], "whoosh", -22))
            hold = min(1.55, max(1.1, d * 0.3))
            keys.append({"t": g1 + hold, "x": cpos[0], "y": cpos[1], "z": 1.05, "r": 0.0})
            frm = last_card_year or (year - rng.choice([6, 8, 10, 12]))
            card_d = {"pos": cpos, "t": g1 + 0.05, "from": int(frm), "to": int(year), "small": ""}
            sfx.append((s["start"] + g1 + 0.05 + 0.74, "thump", -15))
            for k in range(min(12, abs(int(year) - int(frm)))):
                sfx.append((s["start"] + g1 + 0.15 + k * 0.05, "tick", -31))
            chain_tmp = chain + [{"pos": cpos, "img": "", "w": 1}]
            chain, saved = chain_tmp, chain
            ppos = free_spot(cpos)
            chain = saved
            g2 = g1 + hold
            t_land = g2 + 0.38
            keys.append({"t": g2 + 0.72, "x": ppos[0], "y": ppos[1], "z": 1.0, "r": 0.0, "dip": 0.2, "roll": rng.choice([-1.2, 1.2])})
            sfx.append((s["start"] + g2, "whoosh", -22))
            last_card_t, last_card_year = s["start"], year
        elif mode == "glide":
            ppos = free_spot(src)
            t_land = 0.32
            keys.append({"t": 0.68, "x": ppos[0], "y": ppos[1], "z": 1.0, "r": 0.0, "dip": 0.26, "roll": rng.choice([-1.6, 1.6])})
            sfx.append((s["start"] - 0.03, "whoosh", -21))
        elif mode == "aside":
            old = chain[-1]
            ppos = old["pos"]
            sx = rng.choice([-1, 1])
            old_to = (old["pos"][0] + sx * W * 0.46, old["pos"][1] + rng.uniform(-0.2, 0.2) * H)
            old["move"] = {"to": old_to, "s": 0.56, "r": old["rot"] + sx * rng.uniform(4, 7)}
            t_land = 0.42
            keys.append({"t": 0.34, "x": ppos[0] + sx * W * 0.08, "y": ppos[1], "z": 0.86, "r": 0.0})
            keys.append({"t": 0.95, "x": ppos[0], "y": ppos[1], "z": 1.0, "r": 0.0})
            sfx.append((s["start"], "slide", -23))
        else:                                             # first print / after a film clip
            ppos = src
            t_land = 0.05
            keys = [dict(cam, t=0.0, z=0.97)]

        rot = rng.choice([-1, 1]) * rng.uniform(1.4, 4.2)
        ent = rng.choice([(0, -0.30 * H, 7), (-0.32 * W, -0.10 * H, -8), (0.32 * W, -0.12 * H, 8), (0.05 * W, 0.28 * H, -6)])
        it.update(pos=ppos, rot=rot, drop={"t": t_land, "from": ent})
        sfx.append((s["start"] + t_land + 0.10, "paper", -16))
        # labels: a new person -> name; a new year (when no card shows it) -> year
        lt = t_land + 0.45
        size = max(22, round(min(w, W * 0.7) * 0.034))
        if name and name != last_name:
            txt = name.upper()[:30]
            it["labels"].append({"text": txt, "t": lt, "cps": 20, "size": size})
            typing(lt, txt, 20, s["start"])
            lt += len(txt) / 20 + 0.15
        if year and year != last_year and mode != "card":
            txt = str(year)
            it["labels"].append({"text": txt, "t": lt, "cps": 14, "size": round(size * 0.86)})
            typing(lt, txt, 14, s["start"])
            lt += len(txt) / 14
        if it["labels"]:
            sfx.append((s["start"] + lt + 0.08, "ding", -30))
        if name and name not in circled and d >= 3.0:
            try:
                has_face = bool(PRINTS.get_base(it)[1]["face"])
            except Exception:                            # noqa: BLE001
                has_face = False
            if has_face:                                  # red pen circles the face (first time this person is seen)
                it["pen"] = {"t": min(d - 0.7, lt + 0.35), "dur": 0.5}
                it["pen_req"] = True
                sfx.append((s["start"] + it["pen"]["t"], "pen", -22))
        last_name = name or last_name
        last_year = year or last_year

        # settled camera: slow push toward the print (a little toward the face), slight tilt
        arrive = max(k["t"] for k in keys)
        end_z = rng.uniform(1.045, 1.08)
        dx, dy = rng.uniform(-0.03, 0.03) * W, rng.uniform(-0.01, 0.02) * H + 0.035 * H   # print sits above the captions
        for k in keys:                                    # every key that looks at the new print: slightly lower
            if k is not keys[0] and abs(k["x"] - ppos[0]) < 1 and abs(k["y"] - ppos[1]) < 1:
                k["y"] += 0.035 * H
        if arrive < d:
            keys.append({"t": d, "x": ppos[0] + dx, "y": ppos[1] + dy, "z": end_z, "r": rng.uniform(-0.6, 0.6)})
        # earlier prints stay where they are (or slide aside)
        items = []
        for c in chain[-3:]:
            k0 = {"t": 0, "x": c["pos"][0], "y": c["pos"][1], "s": c.get("s", 1.0), "r": c["rot"]}
            ks = [k0]
            if c.get("move"):
                mv = c.pop("move")
                ks.append({"t": 0.62, "x": mv["to"][0], "y": mv["to"][1], "s": mv["s"], "r": mv["r"]})
                c["pos"], c["s"], c["rot"] = mv["to"], mv["s"], mv["r"]
            items.append(dict(c, keys=ks, drop=None))
        it["keys"] = [{"t": 0, "x": ppos[0], "y": ppos[1], "s": 1.0, "r": rot}]
        items.append(it)
        s["dz"] = {"kind": "desk", "cam": keys, "items": items, "card": card_d, "flash": after_clip}
        after_clip = False
        # in later scenes this print is finished: labels typed, pen drawn
        done = dict(it, labels=[dict(lb, t=-99) for lb in it["labels"]],
                    pen={"t": -99, "dur": 0.5} if it.get("pen") and it.get("pen_req") else None, drop=None)
        if it.get("pen_req") and name:
            circled.add(name)
        chain = (chain + [done])[-3:]
        cam = {k: keys[-1][k] for k in ("x", "y", "z", "r")}
    sfx.append((0.0, "projector", -40))
    log(f"  dossier plan: {sum(1 for h in hist if h == 'card')} date cards, {hist.count('glide')} glides, "
        f"{hist.count('aside')} slide-asides, {hist.count('detail')} close-ups, {len(sfx)} sound effects")
    return sfx


PRINTS = Prints()


# ------------------------------------------------------------------ frames
def _kf_item(keys, t):
    if len(keys) == 1 or t <= keys[0]["t"]:
        k = keys[0]
        return k["x"], k["y"], k["s"], k["r"]
    a, b = keys[0], keys[-1]
    e = ease_io((t - a["t"]) / max(1e-6, b["t"] - a["t"]))
    return tuple(a[q] + (b[q] - a[q]) * e for q in ("x", "y", "s", "r"))


def _cam_M(dz, t, W, H):
    x, y, z, r = cam_at(dz["cam"], t)
    x += 0.7 * math.sin(t * 23.1) + 0.4 * math.sin(t * 41.3)       # gate weave
    y += 0.6 * math.sin(t * 19.7 + 1) + 0.3 * math.sin(t * 37.9)
    return cam_matrix(x, y, z, r, W, H)


def frame(dz, t, W, H, desk, n=0):
    """One frame (HxWx3 uint8 RGB)."""
    M = _cam_M(dz, t, W, H)
    img = desk.render(M, W, H)
    cd = dz.get("card")
    if cd and t >= cd["t"]:
        L = card_layer(cd, t - cd["t"], W, H)
        blit(img, premul(L), M @ _T(cd["pos"][0] - L.width / 2, cd["pos"][1] - L.height / 2))
    for it in dz["items"]:
        dr = it.get("drop")
        if dr and t < dr["t"]:
            continue
        px, py, sc, rot = _kf_item(it["keys"], t)
        alpha = 1.0
        if dr:
            u = t - dr["t"]
            sp = spring(u)
            sc *= 1.28 - 0.28 * sp
            rot += dr["from"][2] * (1 - sp)
            px += dr["from"][0] * (1 - min(1.0, sp))
            py += dr["from"][1] * (1 - min(1.0, sp))
            alpha = _c01(u / 0.09)
        cv, meta = PRINTS.canvas(it, t)
        ax, ay = meta["anchor"]
        blit(img, cv, M @ _T(px, py) @ _R(rot) @ _S(sc) @ _T(-ax, -ay), alpha)
    rng = random.Random(n * 7919 + 13)                               # dust specks / hair (a few frames only)
    if rng.random() < 0.22:
        for _ in range(rng.randint(1, 3)):
            c = (226, 216, 196) if rng.random() < 0.5 else (0, 0, 0)
            cv2.circle(img, (int(rng.uniform(0, W)), int(rng.uniform(0, H))), rng.randint(1, 3), c, -1, cv2.LINE_AA)
        if rng.random() < 0.12:
            cx, cy = int(rng.uniform(0, W)), int(rng.uniform(0, H))
            cv2.line(img, (cx, cy), (cx + rng.randint(-40, 40), cy + rng.randint(10, 60)), (190, 182, 165), 1, cv2.LINE_AA)
    if dz.get("flash") and t < 0.32:                                 # light-burn after a film clip
        k = (1 - t / 0.32) ** 2 * 0.75
        img = (img * (1 - k) + np.array((255, 226, 180), np.float32) * k).astype(np.uint8)
    return img


def motion(dz, t, W, H):
    """Screen movement (px per frame) of the desk at the screen centre."""
    M0, M1 = _cam_M(dz, t, W, H), _cam_M(dz, t + 1 / FPS, W, H)
    p = np.linalg.inv(M0) @ np.array([W / 2, H / 2, 1.0])
    q = M1 @ p
    return q[0] - W / 2, q[1] - H / 2


def motion_blur(F, vx, vy, shutter=0.5):
    """Directional blur along the camera movement (like a real 180-degree shutter): no ghost copies."""
    vx, vy = vx * shutter, vy * shutter
    L = math.hypot(vx, vy)
    n = int(min(16, max(3, L / 3)))
    m = int(math.ceil(max(abs(vx), abs(vy)) / 2)) + 1
    H, W = F.shape[:2]
    P = cv2.copyMakeBorder(F, m, m, m, m, cv2.BORDER_REPLICATE)
    acc = np.zeros((H, W, 3), np.uint32)
    for k in range(n):
        f = -0.5 + k / (n - 1)
        dx, dy = int(round(f * vx)), int(round(f * vy))
        acc += P[m + dy:m + dy + H, m + dx:m + dx + W]
    return (acc // n).astype(np.uint8)


def render_scene(dz, out, W, H, frames, t_off, sub, preset, log, desk, n0=0):
    """Renders one desk scene: frames piped to ffmpeg (+ film look + subtitles)."""
    import render
    import speech
    vf = FILM_VF
    if sub:
        vf += f",subtitles='{speech.ff_path(sub)}':fontsdir='{speech.ff_path(HERE)}'"
    vf += ",format=yuv420p"
    cmd = [render.FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-vf", vf, "-frames:v", str(frames), "-an",
           "-c:v", "libx264", "-preset", preset, "-crf", "20" if preset == "veryfast" else "22",
           "-pix_fmt", "yuv420p", "-r", str(FPS), "-threads", "2", out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=NO_WINDOW)
    try:
        for k in range(frames):
            t = t_off + k / FPS
            if dz["kind"] == "desk":
                im = frame(dz, t, W, H, desk, n0 + k)
                vx, vy = motion(dz, t, W, H)
                if math.hypot(vx, vy) > 8:                           # glide: motion blur along the movement
                    im = motion_blur(im, vx, vy)
            else:                                                    # no photo at all: empty desk, slow drift
                im = frame({"cam": [{"t": 0, "x": 0, "y": 0, "z": 1.0}, {"t": 60, "x": 600, "y": 80, "z": 1.1}],
                            "items": [], "flash": dz.get("flash")}, t, W, H, desk, n0 + k)
            p.stdin.write(np.ascontiguousarray(im).tobytes())
        p.stdin.close()
    except (BrokenPipeError, OSError):
        pass
    err = p.stderr.read().decode("utf-8", "replace")
    if p.wait():
        log(err[-1200:])
        raise RuntimeError("ffmpeg failed (dossier scene)")


# ------------------------------------------------------------------ sound effects (synthesised: no downloads, no claims)
SR = 48000


def _band(n, lo, hi, rng):
    x = rng.standard_normal(n)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1 / SR)
    X *= np.exp(-((np.log(np.maximum(f, 1) / math.sqrt(lo * hi))) / (0.6 * math.log(hi / lo) + 1e-6)) ** 2)
    y = np.fft.irfft(X, n)
    return y / (np.abs(y).max() + 1e-9)


def _sounds(seed=5):
    rng = np.random.default_rng(seed)
    t = lambda d: np.arange(int(d * SR)) / SR      # noqa: E731
    out = {}
    for k in range(4):                                         # typewriter keys (4 variants)
        n = t(0.06)
        click = _band(len(n), 1800 + 500 * k, 7000, rng) * np.exp(-n / 0.0045)
        body = np.sin(2 * math.pi * (160 + 25 * k) * n) * np.exp(-n / 0.014) * 0.55
        out[f"key{k}"] = click + body
    n = t(0.9)
    out["ding"] = (np.sin(2 * math.pi * 2093 * n) + 0.35 * np.sin(2 * math.pi * 4186 * n)) * np.exp(-n / 0.22)
    n = t(0.4)
    out["paper"] = (_band(len(n), 400, 5000, rng) * np.minimum(1, n / 0.008) * np.exp(-n / 0.07)
                    + 0.7 * np.sin(2 * math.pi * 85 * n) * np.exp(-n / 0.045))
    n = t(0.5)
    out["slide"] = _band(len(n), 600, 4500, rng) * np.sin(math.pi * n / n[-1]) ** 1.5
    n = t(0.62)
    env = np.sin(math.pi * n / n[-1]) ** 2
    lowp, hip = _band(len(n), 150, 900, rng), _band(len(n), 900, 5000, rng)
    mix = n / n[-1]
    out["whoosh"] = (lowp * (1 - np.sin(math.pi * mix)) + hip * np.sin(math.pi * mix)) * env
    n = t(0.55)
    mod = np.repeat(rng.uniform(0.35, 1.0, int(len(n) / (SR / 40)) + 2), int(SR / 40))[:len(n)]
    out["pen"] = _band(len(n), 2500, 9000, rng) * mod * np.sin(math.pi * n / n[-1]) ** 0.6
    n = t(0.5)
    out["thump"] = np.sin(2 * math.pi * 55 * n) * np.exp(-n / 0.10) + 0.6 * _band(len(n), 90, 500, rng) * np.exp(-n / 0.03)
    n = t(0.03)
    out["tick"] = _band(len(n), 3000, 9000, rng) * np.exp(-n / 0.003)
    n = t(4.0)                                                 # projector loop: soft rumble + 24 fps clatter
    rum = _band(len(n), 60, 700, rng) * 0.6
    clat = np.zeros(len(n))
    for k in range(int(4.0 * 24)):
        a = int(k * SR / 24)
        m = min(len(n) - a, int(0.01 * SR))
        clat[a:a + m] += _band(m, 1500, 6000, rng)[:m] * np.exp(-np.arange(m) / (0.0025 * SR)) * 0.5
    loop = rum + clat
    fade = int(0.2 * SR)
    loop[:fade] *= np.linspace(0, 1, fade)
    loop[-fade:] *= np.linspace(1, 0, fade)
    out["projector"] = loop
    for k, v in out.items():
        out[k] = (v / (np.abs(v).max() + 1e-9)).astype(np.float32)
    return out


def sfx_track(events, total, out, voice_db=None, log=print):
    """All sound effects on one track (WAV, 48 kHz). Levels follow the narration's loudness."""
    snd = _sounds()
    off = (voice_db + 20.0) if voice_db is not None else 0.0           # quieter narration -> quieter effects
    off += float(os.environ.get("DOSSIER_SFX_DB", "0"))
    N = int((total + 1) * SR)
    tr = np.zeros(N, np.float32)
    for t0, name, db in events:
        if name == "projector":
            g = 10 ** ((db + off) / 20)
            v = snd[name]
            hop = len(v) - int(0.2 * SR)
            for a in range(0, N, hop):
                m = min(len(v), N - a)
                tr[a:a + m] += v[:m] * g
            continue
        v = snd.get(name)
        if v is None:
            continue
        a = int(max(0.0, t0) * SR)
        if a >= N:
            continue
        m = min(len(v), N - a)
        tr[a:a + m] += v[:m] * 10 ** ((db + off) / 20)
    tr = np.tanh(tr * 1.2) / 1.2                                       # soft limiter, never clips
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((tr * 32000).astype(np.int16).tobytes())
    log(f"  sound effects track: {len(events)} effects")
    return out
