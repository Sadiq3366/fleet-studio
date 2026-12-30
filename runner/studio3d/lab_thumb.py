"""Thumbnail of the "lab" style: three rounds side by side (low, middle, high), number on top, arrows between them.

    python lab_thumb.py KEY WORKDIR OUT.jpg      WORKDIR = the _work_ folder of lab_make.py (r0.npz ...)
Each panel is drawn again in Blender, large and close, at the moment when the three rounds look most different."""
import json
import os
import re
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.dirname(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import cv2  # noqa: E402

import lab_scenes as LS  # noqa: E402
import lab_hero  # noqa: E402,F401  (adds the strong scenes)
import lab_mix  # noqa: E402,F401  (adds the big library)
import lab_goal  # noqa: E402,F401  (adds the experiments with a goal)

PW, PH = 852, 1440                                           # one panel; the picture is 3 x this, saved as 1280x720


def points(D):
    """everything that moves by physics: frames x points x 3"""
    n = len(D["pos"])
    k8 = lambda a: a.astype(np.float32) / 8000 if a.dtype == np.int16 else a                                       # noqa: E731
    return np.concatenate([k8(D[k]).reshape(n, -1, 3)[:, ::(8 if k in ("hair", "fluid") else 3 if k.startswith("skin") else 1)] for k in D.files
                           if k in ("balls", "hair", "fluid", "manyp") or k.startswith("skin")], 1)


def moments(S, ztext):
    """the best moment of every panel: in view, below the words, already touching something, and the three pictures
    as different as possible, with the middle one really in between"""
    C, fits = [], True
    for s in S:
        z0, q = s[0][s[0, :, 2] > -3][:, 2].mean(), []         # splinters wait far below until the glass breaks: they do not count
        for f in range(10, len(s), 2):
            p = s[f][s[f, :, 2] > -3]
            if len(p) < 4:
                continue
            ok = (np.abs(p[:, 0]) < .8) & (p[:, 2] > -.3) & (p[:, 2] < ztext)
            fall = z0 - 4.9 * (f / 30) ** 2                  # still in free fall = nothing has happened yet
            if ok.mean() > .45 and (p[:, 2] > ztext).mean() < .04 and p[:, 2].mean() > fall + .22:
                v = p[ok]
                q.append((f, v[:, 2].mean() * 1.4, v[:, 0].std() * 1.5, v[:, 2].std() * 2.2, ok.mean() * .5))
        fits &= bool(q)
        C.append(np.array(q[::max(1, len(q) // 28)] if q else [(min(len(s) - 1, 30), 0, 0, 0, 0)]))
    e = C[2][:, 2]                                           # the strongest round shows what happened: not the glass that is still whole
    if len(e) > 3 and e.max() > 1.35 * max(1e-6, e.min()):
        C[2] = C[2][e >= e.min() + .55 * (e.max() - e.min())]
    A, B, D = (c[:, 1:] for c in C)
    ab = np.linalg.norm(A[:, None] - B[None], axis=2)
    bd = np.linalg.norm(B[:, None] - D[None], axis=2)
    ad = np.linalg.norm(A[:, None] - D[None], axis=2)
    q = ab[:, :, None] + bd[None] + ad[:, None, :] + 2.5 * np.minimum(ab[:, :, None], bd[None])
    ta, tb, td = (c[:, 0] / 30 for c in C)                   # close in time: the setting makes the difference, not the clock
    late = np.maximum(np.maximum(ta[:, None, None], tb[None, :, None]), td[None, None])
    q = q - 1.6 * (late - np.minimum(np.minimum(ta[:, None, None], tb[None, :, None]), td[None, None]))
    za, zb, zd = A[:, 0], B[:, 0], D[:, 0]                   # the middle picture shows the way from one to the other
    q = q - 2.0 * np.abs(zb[None, :, None] - (za[:, None, None] + zd[None, None]) / 2)
    i, j, k = np.unravel_index(int(q.argmax()), q.shape)
    return [int(C[0][i, 0]), int(C[1][j, 0]), int(C[2][k, 0])], fits


def landing(D, half, ztext):
    """steel ball on jelly: the ball is pressed into the jelly, whole in the picture and below the words"""
    F, fits = [], True
    for d in D:
        x, b = d["skin0"].astype(np.float32) / 8000, d["skin1"].astype(np.float32) / 8000
        c = b.mean(1)
        r = np.linalg.norm(b[0] - c[0], axis=1).max()
        near = (np.linalg.norm(x - c[:, None], axis=2) < r * 1.15).sum(1)
        ok = (np.abs(c[:, 0]) < half - .6 * r) & (c[:, 2] + r < ztext) & (c[:, 2] > 0) & (near >= 3)
        fits &= bool(ok.any())
        t = np.nonzero(ok if ok.any() else near >= near.max())[0]
        F.append(int(t[min(len(t) - 1, 6)]))
    return F, fits


def short(txt):
    """'Softness 50%' -> 'SOFT 50%', '10,000 Brushes' -> '10,000': readable on a phone"""
    if txt.startswith("Softness"):
        return "SOFT " + txt.split()[1]
    if txt.startswith("Thickness"):
        return "THICK " + txt.split()[1]
    if txt.startswith("Gravity"):
        return txt.split(": ")[1].upper()
    m = re.match(r"^([\d,]+) (Brushes|Balls|Cubes|Soft Balls|Glass Balls|Rings|Capsules)$", txt)
    if m:
        return m[1]
    m = re.search(r"[\d.,]+ ?(%|cm|mm|kg|°|m/s|RPM|Hz|km/h|m|Claps/s|Turns?|Liters?)?", txt)
    if not m:                                                # "Glass", "Cube"
        return txt.upper()
    if re.fullmatch(r"[\d.,]+ m", m[0].strip()):            # metres stay small
        return m[0].strip()
    return m[0].strip().upper().replace("CM", "cm").replace("KG", "kg").replace("M/S", "m/s").replace("KM/H", "km/h").replace("MM", "mm").replace("HZ", "Hz").replace("CLAPS/S", "x")


def arrow(im, cx, cy, s, c0, c1):
    """fat arrow with a colour run and a soft shadow, drawn 4x larger and scaled down"""
    H, W = im.shape[:2]
    x = np.array([-1, .18, .18, 1, .18, .18, -1]) * s
    y = np.array([-.21, -.21, -.52, 0, .52, .21, .21]) * s
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.round(np.stack([cx + x, cy + y], 1) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    sh = cv2.GaussianBlur(np.roll(m, (int(s * .07), int(s * .05)), (0, 1)), (0, 0), s * .06).astype(np.float32)[..., None] / 255 * .55
    im = im * (1 - sh)
    g = np.clip((np.arange(W) - cx + s) / (2 * s), 0, 1)[None, :, None]
    a = m.astype(np.float32)[..., None] / 255
    return im * (1 - a) + (np.array(c0) * (1 - g) + np.array(c1) * g) * a


def words(im, txt, cx, y, size):
    from PIL import Image, ImageDraw, ImageFilter, ImageFont
    H, W = im.shape[:2]
    ft = ImageFont.truetype(os.path.join(os.path.dirname(HERE), "Inter.woff2"), size)
    try:
        ft.set_variation_by_axes([32, 900] if len(ft.get_variation_axes()) > 1 else [900])
    except OSError:
        pass
    a, sh = Image.new("L", (W, H), 0), Image.new("L", (W, H), 0)
    ImageDraw.Draw(a).text((cx, y), txt, 255, ft, anchor="mm")
    ImageDraw.Draw(sh).text((cx + size * .05, y + size * .06), txt, 255, ft, anchor="mm", stroke_width=max(2, size // 14))
    sh = np.asarray(sh.filter(ImageFilter.GaussianBlur(size * .035)), np.float32)[..., None] / 255 * .9
    a = np.asarray(a, np.float32)[..., None] / 255
    return im * (1 - sh) * (1 - a) + 255 * a


def red_arrow(im, x0, x1, y, lift, w):
    """a curved red arrow with a white edge: from before to after"""
    t = np.linspace(0, 1, 60)
    p = np.stack([x0 + (x1 - x0) * t, y + lift * 4 * t * (1 - t)], 1)
    d = p[-1] - p[-6]
    d /= np.linalg.norm(d)
    n = np.array([-d[1], d[0]])
    head = np.array([p[-1] + d * w * 2.2, p[-1] + n * w * 1.9 - d * w * .8, p[-1] - n * w * 1.9 - d * w * .8])
    im = np.ascontiguousarray(np.clip(im, 0, 255).astype(np.uint8))
    for c, e in (((255, 255, 255), w * .55), ((36, 28, 232), 0)):                    # BGR
        cv2.polylines(im, [np.round(p * 16).astype(np.int32)], False, c, int(w + 2 * e), cv2.LINE_AA, 4)
        m = head.mean(0)
        h = m + (head - m) * (1 + e * 1.6 / w)
        cv2.fillPoly(im, [np.round(h * 16).astype(np.int32)], c, cv2.LINE_AA, 4)
    return im.astype(np.float32)


def make(key, work, out, samples=64, badge=None, style="three"):
    """style: three = the same test three times, two = before and after with a red arrow"""
    from make import find_blender
    work = os.path.abspath(work)
    ks, lab = LS.levels(key)
    pick = [0, len(ks) // 2, len(ks) - 1]
    if key.endswith("|hairs") or key == "hair_ring":                               # ten hairs are hardly seen: start with some
        pick = [1, 2, 3]
    D = [np.load(os.path.join(work, f"r{i}.npz"), allow_pickle=False) for i in pick]
    S = [points(d) for d in D]
    P = np.vstack([s[len(s) // 4:].reshape(-1, 3) for s in S])
    P = P[(P[:, 2] > -.1) & (P[:, 2] < 1.6)]
    half = float(np.clip(np.percentile(np.abs(P[:, 0]), 78) + .07, .45, .74)) if len(P) else .75
    for _ in range(7):                                       # step back until every panel has a moment below the words
        height = 2 * half * PH / PW
        at = (0, 0, -.30 * half / .58 + height / 2)
        F, fits = landing(D, half, at[2] + .26 * height) if "/weight" in key else moments(S, at[2] + .26 * height)
        if fits:
            break
        half *= 1.09
    if style == "two":                                       # the start and the best moment of the strongest round
        s, z = S[2], at[2] + .26 * height
        see = ((np.abs(s[..., 0]) < .95) & (s[..., 2] > -.3) & (s[..., 2] < z)).mean(1)
        early = np.nonzero(see[:max(1, F[2] - 7)] > .85)[0]
        move = np.linalg.norm(s[early[0]] - s[F[2]], axis=1).mean() if len(early) else 0
        if move > .12:
            pick, F = [pick[2], pick[2]], [int(early[0]), F[2]]
        else:
            style = "three"
    W1 = PW if style == "three" else 1400                    # two panels lie over each other: the border is slanted
    panels = []
    for j, i in enumerate(pick):
        with open(os.path.join(work, f"r{i}.json"), encoding="utf-8") as h:
            sc = json.load(h)
        sc["cam"] = dict(height=height, at=at, tilt=14)
        sp, od = os.path.join(work, f"t{i}.json"), os.path.join(work, f"thumb{i}")
        with open(sp, "w", encoding="utf-8") as h:
            json.dump(sc, h)
        fr = F[j]
        path = os.path.join(od, f"f_{fr:05d}.png")
        if os.path.isfile(path):
            os.remove(path)
        job = dict(category="lab", scene=sp, sim=os.path.join(work, f"r{i}.npz"), seed=1, fps=30, res=[W1, PH], engine=os.environ.get("STUDIO3D_ENGINE", "EEVEE"),
                   samples=samples, motion_blur=False, look="AgX - Medium High Contrast", out=od, frame_list=[fr])
        jp = os.path.join(work, f"tjob{i}.json")
        with open(jp, "w", encoding="utf-8") as h:
            json.dump(job, h)
        r = subprocess.run([find_blender(), "-b", "--factory-startup", "--python-exit-code", "1", "-P", os.path.join(HERE, "bl", "run.py"), "--", jp],
                           capture_output=True, text=True, errors="replace")
        if r.returncode:
            raise RuntimeError((r.stdout + r.stderr)[-1200:])
        im = cv2.imread(path)
        soft = cv2.GaussianBlur(im, (0, 0), 2.0)             # crisp and rich: it is seen small
        im = cv2.addWeighted(im, 1.5, soft, -.5, 0)
        h = cv2.cvtColor(im, cv2.COLOR_BGR2HSV).astype(np.float32)
        h[..., 1] = np.clip(h[..., 1] * 1.22, 0, 255)
        panels.append(cv2.cvtColor(h.astype(np.uint8), cv2.COLOR_HSV2BGR))
    names = [short(LS.words(lab, ks[i])) for i in pick]
    if style == "two":
        full, lean = 3 * PW, 110
        A, B = np.zeros((PH, full, 3), np.float32), np.zeros((PH, full, 3), np.float32)
        A[:, :W1], B[:, full - W1:] = panels[0], panels[1]
        x = full / 2 + lean * (1 - 2 * np.arange(PH) / PH)[:, None] - np.arange(full)[None]
        im = np.where((x > 0)[..., None], A, B)
        im[np.abs(x) < 7] = 255
        im = red_arrow(im, full * .30, full * .66, PH * .87, 90, 34)
        im = words(im, names[1], full * .75, 150, 150 if len(names[1]) <= 6 else 118)
        names = []
    else:
        im = np.hstack(panels).astype(np.float32)
        for x in (PW, 2 * PW):
            im[:, x - 6:x + 6] = 255
    H, W = im.shape[:2]
    size = 150 if max(map(len, names), default=0) <= 6 else 108
    for j, t in enumerate(names):
        im = words(im, t, PW * (j + .5), 150, size)
    im = cv2.resize(np.clip(im, 0, 255).astype(np.uint8), (1280, 720), interpolation=cv2.INTER_AREA)
    if badge:                                                # "4K" / "4K 60 FPS": only what is true
        import importlib.util
        q = importlib.util.spec_from_file_location("sims_board", os.path.join(os.path.dirname(HERE), "sims", "board.py"))
        sys.path.insert(1, os.path.join(os.path.dirname(HERE), "sims"))
        B = importlib.util.module_from_spec(q)
        q.loader.exec_module(B)
        im = im[:, :, ::-1].copy()
        B.badge(im, *badge)
        im = im[:, :, ::-1]
    cv2.imwrite(out, im, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return dict(style=style, frames=F, names=names, height=round(height, 2))


def sketch(key, work, out):
    """the chosen moments as dots, without Blender: a quick look"""
    ks = LS.levels(key)[0]
    pick = [1, 2, 3] if key.endswith("|hairs") else [0, len(ks) // 2, len(ks) - 1]
    S = [points(np.load(os.path.join(work, f"r{i}.npz"))) for i in pick]
    (F, _), im = moments(S, 1.3), np.zeros((300, 540, 3), np.uint8)
    for j in range(3):
        for x, _, z in S[j][F[j]]:
            if abs(x) < .8:
                cv2.circle(im, (int(90 + 180 * j + x * 105), int(250 - z * 125)), 2, (90, 200, 255), -1)
    cv2.imwrite(out, im)
    return F


if __name__ == "__main__":
    print(make(*sys.argv[1:4]))
