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
    def ink(dy, edge, blur):
        m = Image.new("L", (W, H), 0)
        ImageDraw.Draw(m).text((cx, y + dy), txt, 255, ft, anchor="mm", stroke_width=edge)
        return np.asarray(m.filter(ImageFilter.GaussianBlur(blur)) if blur else m, np.float32)[..., None] / 255
    q = size / 124                                           # white to gold letters, a dark edge, a soft shadow: small, but readable on every wall
    a, edge, sh = ink(0, 0, 0), ink(round(3 * q), round(9 * q), 1.5), ink(round(12 * q), round(10 * q), 16 * q) * .7
    g = np.clip((np.arange(H) - y) / (.72 * size) + .5, 0, 1)[:, None, None]
    im = im * (1 - sh)
    im = im * (1 - edge) + np.array([22, 18, 16]) * edge                                     # BGR
    return im * (1 - a) + (np.array([255, 255, 255]) * (1 - g) + np.array([40, 196, 255]) * g) * a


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


WORDS = dict(magfield="MAGNET", lawn="GRASS", roller="GRASS", gears="CRUSH", pond="WATER", splash="SPLASH", lavaflow="LAVA", meteor="METEOR", crane="MAGNET", duel="MAGNET", dam="WAVE", tank="WAVE",
             melt="LIQUID GOLD", spinpaint="SPIN", cannon="CANNON", wreck="WRECK", domino="DOMINO", pool="SINK", floors="GLASS", glassdrop="GLASS", pane="GLASS", vase="GLASS", hammer="HAMMER", storm="STORM",
             brushwalls="BRUSH", walls="CRUSH", statue="PAINT", tower="PAINT", cascade="PAINT", slab="IMPACT", keyhole="SQUEEZE", cubefall="CUBES", drop="COLLAPSE", stairs="JELLY")
THING = dict(jelly="JELLY", rod="SOFT BODY", sheet="CLOTH", glass="GLASS", balls="BALLS", cubes="CUBES", brush="BRUSH", paint="PAINT", stack="JELLIES", water="WATER", lava="LAVA")
BEST = ("lavaflow", "splash", "pond", "magfield", "lawn", "gears", "meteor", "roller", "dam", "melt", "wreck", "floors")       # what catches the eye from far away


def word(key):
    """one strong word for what a scene is about"""
    n = key[5:].split("~")[0]
    if "." not in n:
        return WORDS.get(n)
    act, _, thing = n.split(".")
    return dict(press="PRESS", strike="IMPACT", shot="CANNON").get(act) if act in ("press", "strike", "shot") and thing not in ("paint", "glass", "water", "lava") else THING[thing]


WHEN = dict(gears=.25, roller=.48, lawn=.55)               # the best moment where a solid shape does the work: part of the round


def three_worlds(scenes, star):
    """three scenes of a video that look most different: other word, other colour; the main scene is one of them -> [(number, word)]"""
    C = [(i, word(s["key"]), s) for i, s in enumerate(scenes) if s["key"].startswith("goal:") and not s.get("teaser") and word(s["key"])]
    C.sort(key=lambda c: (BEST.index(m) if (m := c[2]["key"][5:].split("~")[0]) in BEST else 20 if m.endswith((".lava", ".water")) else 50, c[0] != star, -c[2].get("score", 0)))
    got = []
    for strict in (True, False):
        for i, w, s in C:
            colour = s["key"].split("@")[1].split(",")[0]
            if len(got) < 3 and w not in [g[1] for g in got] and (not strict or colour not in [g[2] for g in got]):
                got.append((i, w, colour))
    return [(i, w) for i, w, _ in got] if len(got) == 3 else None


def action(D, who=""):
    """the moment of a round with the most to see: far from the start, spread out, fast, and in the picture"""
    x = points(D)
    x = x[:, ::max(1, x.shape[1] // 1500)]
    see = (np.abs(x[..., 0]) < 1.25) & (x[..., 2] > -.25) & (x[..., 2] < 1.7)
    m = np.maximum(1, see.sum(1))
    avg = lambda q: (q * see).sum(1) / m                                                                          # noqa: E731
    mid = np.stack([avg(x[..., i]) for i in range(3)], 1)
    wide = np.sqrt(avg(((x - mid[:, None]) ** 2).sum(2)))
    far = avg(np.linalg.norm(x - x[:1], axis=2))
    go = np.r_[0, avg(np.linalg.norm(np.diff(x, axis=0, prepend=x[:1]), axis=2))[1:]]
    one = lambda q: q / max(1e-6, np.percentile(q, 98))                                                           # noqa: E731
    bend = np.abs(wide - wide[2])                            # pressed, stretched or blown apart
    q = (.6 * one(far) + 1.1 * one(bend) + .7 * np.minimum(1.2, one(go))) * np.clip(see.mean(1) * 1.4, 0, 1)
    kind = who.split(".")[0]
    if kind in ("fall", "spin", "shake"):                    # the material on the machine, not the drops that are left afterwards
        near = ((np.abs(x[..., 0]) < .8) & (np.abs(x[..., 1]) < .8) & (x[..., 2] > .06) & (x[..., 2] < 1.3)).mean(1)
        q = q * (near / max(1e-6, near[8:].max())) ** 1.5
    elif kind == "shot":                                     # at the target, not just out of the barrel
        way = np.abs(mid[:, 0] - mid[0, 0])
        q = np.where(way > .5 * way.max(), q, 0)
    q[:8] = 0
    return int(q.argmax()) if q.max() > 0 else len(q) // 2


def close(S, D, f, turn):
    """camera for a tall panel: the action and as much of the machine as fits, room for the word above"""
    c = S["cam"]
    az, tilt = (turn if turn is not None else c.get("az", 0)), max(14, min(24, c.get("tilt", 14))) if turn is None else 30
    e, a = np.radians(tilt), np.radians(az)
    right, up = np.array([np.cos(a), np.sin(a), 0]), np.array([-np.sin(a) * np.sin(e), np.cos(a) * np.sin(e), np.cos(e)])
    p = points(D)[f]
    p = p[(np.abs(p[:, 0]) < 1.25) & (p[:, 2] > -.1) & (p[:, 2] < 1.9)]
    u, v = np.percentile(p @ right, [4, 96]), np.percentile(p @ up, [2, 97])
    U, V = [u], [v]
    for q, x in zip(S["prims"], D["pos"][f].astype(float)):
        r = max(q["size"][:2]) if q["kind"] != "sphere" else q["size"][0]
        if q["mat"] != "none" and -.02 < x[2] < 1.7 and r < .8 and abs(x[0]) < 1.4:
            r = min(r, .5)
            U.append((x @ right - r * .8, x @ right + r * .8))
            V.append((x @ up - r * .5, x @ up + r * .7))
    U, V = np.array(U), np.array(V)
    lo, hi = max(V[:, 0].min(), -.25), min(V[:, 1].max(), 2.0)
    wide = U[:, 1].max() - U[:, 0].min()
    mid = (U[:, 1].max() + U[:, 0].min()) / 2 if wide < 1.25 else float(np.clip((U[:, 1].max() + U[:, 0].min()) / 2, u[0] + .1, u[1] - .1) if u[1] - u[0] > .3 else (u[0] + u[1]) / 2)
    h = float(np.clip(max((hi - lo) / .66, min(wide, 1.30 if turn is None else 1.05) * 1.08 * PH / PW), 1.1, 2.5))
    at = right * mid
    at[2] += (lo - max(.12 * h, (.80 * h - (hi - lo)) * .5) + h / 2 - at @ up) / np.cos(e)
    return dict(height=h, at=[float(q) for q in at], tilt=tilt, az=az)


def worlds(items, work, out, look, samples=64, badge=None, res=None):
    """items = three (files of a round, word): three different scenes in the same studio, one strong word above each"""
    from make import find_blender
    work, panels, F = os.path.abspath(work), [], []
    for n, (stem, w, wide, *who) in enumerate(items):
        with open(stem + ".json", encoding="utf-8") as h:
            S = json.load(h)
        D = np.load(stem + ".npz", allow_pickle=False)
        f = int(WHEN[who[0]] * len(D["pos"])) if who and who[0] in WHEN else action(D, who[0] if who else "")
        S["cam"], S["look"], S["light"] = close(S, D, f, (30 if n != 2 else -30) if wide else None), look, "soft"
        F.append(f)
        sp, od, jp = (os.path.join(work, f"w{n}{e}") for e in (".json", "", "_job.json"))
        with open(sp, "w", encoding="utf-8") as h:
            json.dump(S, h)
        path = os.path.join(od, f"f_{f:05d}.png")
        if os.path.isfile(path):
            os.remove(path)
        with open(jp, "w", encoding="utf-8") as h:
            json.dump(dict(category="lab", scene=sp, sim=stem + ".npz", seed=1, fps=30, res=res or [PW, PH], engine=os.environ.get("STUDIO3D_ENGINE", "EEVEE"), samples=samples, motion_blur=False,
                           look="AgX - Medium High Contrast", out=od, frame_list=[f]), h)
        r = subprocess.run([find_blender(), "-b", "--factory-startup", "--python-exit-code", "1", "-P", os.path.join(HERE, "bl", "run.py"), "--", jp], capture_output=True, text=True, errors="replace")
        if r.returncode:
            raise RuntimeError((r.stdout + r.stderr)[-1200:])
        panels.append(rich(cv2.resize(cv2.imread(path), (PW, PH), interpolation=cv2.INTER_CUBIC)))
    im = np.hstack(panels).astype(np.float32)
    for x in (PW, 2 * PW):
        im[:, x - 6:x + 6] = 255
    names = [q[1] for q in items]
    size = 124 if max(map(len, names)) <= 7 else 108 if max(map(len, names)) <= 9 else 88
    for j, t in enumerate(names):
        im = words(im, t, PW * (j + .5), 140, size)
    save(im, out, badge)
    return dict(style="worlds", frames=F, names=names)


def rich(im):
    """crisp and full of colour: it is seen small"""
    im = cv2.addWeighted(im, 1.5, cv2.GaussianBlur(im, (0, 0), 2.0), -.5, 0)
    h = cv2.cvtColor(im, cv2.COLOR_BGR2HSV).astype(np.float32)
    h[..., 1] = np.clip(h[..., 1] * 1.22, 0, 255)
    return cv2.cvtColor(h.astype(np.uint8), cv2.COLOR_HSV2BGR)


def save(im, out, badge=None):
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
        panels.append(rich(cv2.imread(path)))
    names = [short(LS.words(lab, ks[i])) for i in pick]
    if style == "two":
        full, lean = 3 * PW, 110
        A, B = np.zeros((PH, full, 3), np.float32), np.zeros((PH, full, 3), np.float32)
        A[:, :W1], B[:, full - W1:] = panels[0], panels[1]
        x = full / 2 + lean * (1 - 2 * np.arange(PH) / PH)[:, None] - np.arange(full)[None]
        im = np.where((x > 0)[..., None], A, B)
        im[np.abs(x) < 7] = 255
        im = red_arrow(im, full * .30, full * .66, PH * .87, 90, 34)
        im = words(im, names[1], full * .75, 140, 124 if len(names[1]) <= 6 else 100)
        names = []
    else:
        im = np.hstack(panels).astype(np.float32)
        for x in (PW, 2 * PW):
            im[:, x - 6:x + 6] = 255
    H, W = im.shape[:2]
    size = 124 if max(map(len, names), default=0) <= 6 else 96
    for j, t in enumerate(names):
        im = words(im, t, PW * (j + .5), 150, size)
    save(im, out, badge)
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
