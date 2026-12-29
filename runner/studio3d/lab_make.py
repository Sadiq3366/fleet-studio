"""Make one scene of the "lab" style: play every round, draw it in Blender, label, sound, video.

    python lab_make.py "hoop|hairy|hairs" OUTDIR NAME [--res 1080p] [--samples 16]
The camera stands still, so the empty stage is drawn once per round and only the moving part of each frame again."""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.dirname(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import cv2  # noqa: E402

import lab_scenes as LS  # noqa: E402

RES = {"720p": (1280, 720), "1080p": (1920, 1080), "1440p": (2560, 1440), "4k": (3840, 2160)}
SR = 48000


def play(key, k, stem):
    """physics of one round -> stem.npz + stem.json, returns the facts for sound and picture"""
    w, faces, T, pic = LS.make(key, k)
    F = w.run(T, watch=LS.calm)
    d = dict(pos=F["pos"], rot=F["rot"])
    for n in ("balls", "hair"):
        if len(F[n]):
            d[n] = F[n]
    for i, s in enumerate(F["skins"]):
        d[f"skin{i}"] = s
        d[f"face{i}"] = np.array([tuple(t) + (-1,) * (4 - len(t)) for t in faces[i]], np.int32)
    c = {a: (np.round(np.clip(b, -4, 4) * 8000).astype(np.int16) if a in ("balls", "hair") or a.startswith("skin") else b) for a, b in d.items()}
    np.savez_compressed(stem + ".npz", **c)
    with open(stem + ".json", "w", encoding="utf-8") as f:
        json.dump(dict(prims=[{a: q[a] for a in ("kind", "size", "mat", "look")} for q in w.prims], bodies=[dict(mat=b["mat"]) for b in w.skins],
                       balls=pic.get("balls"), hair=pic.get("hair"), cam=dict(height=2.35, at=(0, 0, .80)) if LS.STATIONS[key.split("|")[0]]["top"] < 1.85 else dict(height=2.75, at=(0, 0, .98))), f)
    # frames in which nothing visible moves are drawn once
    n, same = F["frames"], [0]
    S = [d[x].reshape(n, -1) for x in d if not x.startswith("face")]
    for f in range(1, n):
        g = same[-1]
        same.append(g if all(np.abs(a[f] - a[g]).max() < 4e-4 for a in S) else f)
    mats = [q["mat"] for q in w.prims]
    return dict(frames=n, same=same, events=F["events"], rub=F["rub"], mats=mats, soft=[b["soft"] for b in w.bodies], balls=bool(w.balls),
                small=len(w.bodies) > 4, deep=w.deepest(), calm=float(np.abs(w.v).max()))


def label(img, txt):
    """bold white words with a soft dark edge, upper left"""
    from PIL import Image, ImageDraw, ImageFont, ImageFilter
    H, W = img.shape[:2]
    ft = ImageFont.truetype(os.path.join(os.path.dirname(HERE), "Inter.woff2"), int(H * .052))
    try:
        ft.set_variation_by_axes([32, 800] if len(ft.get_variation_axes()) > 1 else [800])
    except OSError:
        pass
    a = Image.new("L", (W, H), 0)
    x, y = int(W * .055), int(H * .095)
    ImageDraw.Draw(a).text((x, y), txt, 255, ft)
    q = max(1, H // 360)
    sh = Image.new("L", (W, H), 0)
    ImageDraw.Draw(sh).text((x + q, y + q), txt, 255, ft, stroke_width=q)
    sh = np.asarray(sh.filter(ImageFilter.GaussianBlur(q * .8)), np.float32)[..., None] / 255 * .72
    a = np.asarray(a, np.float32)[..., None] / 255
    return a, sh


def _click(kind, v, rng):
    """one touch: stone on metal rings high, soft things thump low"""
    f0, dec, parts, noise = {"glass": (2350, .075, (1, 2.32, 4.25), .10), "metal": (1650, .13, (1, 1.51, 2.76, 4.1), .06), "stone": (760, .035, (1, 1.83, 3.1), .35),
                             "soft": (118, .085, (1, 1.6), .25), "tick": (2700, .016, (1, 1.7), .25)}[kind]
    n = int(SR * min(.6, dec * 7))
    t = np.arange(n) / SR
    f0 *= 2 ** (rng.uniform(-3, 3) / 12)
    y = sum(np.sin(2 * np.pi * f0 * p * t + rng.uniform(0, 6)) * np.exp(-t / dec * p ** .7) / (i + 1) for i, p in enumerate(parts))
    z = rng.standard_normal(n)
    if kind in ("soft", "stone"):
        k = 24 if kind == "soft" else 6
        z = np.convolve(z, np.ones(k) / k, "same") * k ** .5
    y += noise * z * np.exp(-t / (dec * .35))
    y[:48] *= np.linspace(0, 1, 48)
    return y * min(1.0, v / 5) ** .8


def join(video, sound_file, out, target=-14.0):
    """picture + sound; the gain is corrected until the FINISHED file (after AAC) measures -14 LUFS"""
    import subprocess
    from sims import notes
    from sims.make import ffmpeg
    gain, limit = 0.0, .84
    for _ in range(6):
        subprocess.run([ffmpeg(), "-y", "-loglevel", "error", "-i", video, "-i", sound_file, "-map", "0:v:0", "-map", "1:a:0",
                        "-af", f"volume={gain:.2f}dB,alimiter=limit={limit}:attack=1:release=60:level=disabled", "-c:v", "copy", "-c:a", "aac",
                        "-b:a", "192k", "-ar", "48000", "-movflags", "+faststart", out], check=True)
        i, tp = notes.loudness(ffmpeg(), out)
        if abs(i - target) < .2 and tp <= -.9:
            break
        gain += target - i
        if tp > -.9:
            limit *= 10 ** ((-1.2 - tp) / 20)
    return i, tp


def sound(R, fps, seed):
    rng = np.random.default_rng(seed)
    total = sum(r["frames"] for r in R) / fps
    out = np.zeros((int(total * SR) + SR, 2))
    t0 = 0.0
    for r in R:
        E = r["events"]
        E = E[np.argsort(E[:, 0])] if len(E) else E
        last, loud = -1.0, 0.0
        gap = .045 if r["balls"] or r["small"] else .085
        for t, x, y, z, v, k, b in E:
            if t - last < gap and v < loud * 1.6 or v < .7 or z < -.6:
                continue
            last, loud = t, v
            m = r["mats"][int(k)] if k >= 0 else "tick"
            soft = b >= 0 and r["soft"][int(b)] > 0
            kind = "soft" if soft else "tick" if m == "tick" else "glass" if m == "glass" else "metal" if m in ("chrome", "steel", "gold") else "stone"
            c = _click(kind, v * (1.0 if not (r["balls"] or r["small"]) else .6), rng)
            i = int((t0 + t) * SR)
            pan = .5 + .3 * np.clip(x / 1.5, -1, 1)
            out[i:i + len(c), 0] += c[:len(out) - i] * (1 - pan) * 1.4
            out[i:i + len(c), 1] += c[:len(out) - i] * pan * 1.4
        if len(r["rub"]):                                    # brush hair: a rustle as loud as the share of bent hairs changes
            q = np.abs(np.gradient(np.asarray(r["rub"]))) + .02 * np.asarray(r["rub"])
            n = int(r["frames"] / fps * SR)
            e = np.interp(np.arange(n) / SR, np.arange(len(q)) / fps, np.convolve(q, np.ones(3) / 3, "same"))
            z = np.diff(rng.standard_normal(n + 1))
            z = np.convolve(z, np.ones(5) / 5, "same")
            i = int(t0 * SR)
            out[i:i + n] += (z * np.minimum(.35, e * 5))[:, None]
        t0 += r["frames"] / fps
    out = out[:int(total * SR)]
    d = int(.031 * SR)                                       # a small room
    for g, k in ((.16, 1), (.09, 2.3), (.05, 4.1)):
        s = int(d * k)
        out[s:] += g * out[:-s, ::-1]
    out[-2400:] *= np.linspace(1, 0, 2400)[:, None]
    return out


def slow_sign(W, H):
    """yellow sign SLOW MOTION in the middle above, for the replays -> (picture, how much of it covers the video), both H x W x 3"""
    from PIL import Image, ImageDraw, ImageFont
    q, txt = 3, "SLOW MOTION"
    ft = ImageFont.truetype(os.path.join(os.path.dirname(HERE), "Inter.woff2"), int(H * .040 * q))
    try:
        ft.set_variation_by_axes([32, 850] if len(ft.get_variation_axes()) > 1 else [850])
    except OSError:
        pass
    b, h = ft.getbbox(txt), int(H * .074)
    tri = int(H * .026)                                      # the sign for slow: a bar and an arrow
    w = int((b[2] - b[0]) / q + h * .95 + tri * 1.9)
    pic, on = Image.new("RGB", (w * q, h * q), (255, 214, 10)), Image.new("L", (w * q, h * q), 0)
    d = ImageDraw.Draw(pic)
    ImageDraw.Draw(on).rounded_rectangle((0, 0, w * q - 1, h * q - 1), h * q * .32, 255)
    x, m = h * .40 * q, h * q / 2
    d.rectangle((x, m - tri * q * .5, x + tri * q * .24, m + tri * q * .5), fill=(17, 17, 20))
    a = x + tri * q * .46
    d.polygon([(a, m - tri * q * .5), (a, m + tri * q * .5), (a + tri * q * .85, m)], fill=(17, 17, 20))
    d.text((x + tri * q * 1.75 - b[0], m - (b[1] + b[3]) / 2), txt, (17, 17, 20), ft)
    pic, on = [np.asarray(i.resize((w, h), Image.LANCZOS)).astype(np.float32) for i in (pic, on)]
    P, A = np.zeros((H, W, 3), np.float32), np.zeros((H, W, 1), np.float32)
    x, y = (W - w) // 2, int(H * .032)
    P[y:y + h, x:x + w], A[y:y + h, x:x + w] = pic[..., ::-1], on[..., None] / 255
    return P, A


def paste(stage, c, b, W, H):
    """put a drawn part back on the empty stage, with a soft seam except at the edge of the picture"""
    im = stage.copy()
    x, y = round(b[0] * W), H - round(b[3] * H)
    h, w = c.shape[:2]
    m = np.ones((h, w), np.float32)
    e = min(round(.022 * W), h // 3, w // 3)
    r = np.linspace(0, 1, e, dtype=np.float32)
    if x > 0:
        m[:, :e] *= r
    if x + w < W:
        m[:, -e:] *= r[::-1]
    if y > 0:
        m[:e] *= r[:, None]
    if y + h < H:
        m[-e:] *= r[::-1, None]
    m = m[..., None]
    im[y:y + h, x:x + w] = (c * m + im[y:y + h, x:x + w] * (1 - m) + .5).astype(np.uint8)
    return im


def blender(job, path):
    from make import find_blender
    with open(path, "w", encoding="utf-8") as f:
        json.dump(job, f)
    p = subprocess.run([find_blender(), "-b", "--factory-startup", "--python-exit-code", "1", "-P", os.path.join(HERE, "bl", "run.py"), "--", path],
                       capture_output=True, text=True, errors="replace")
    if p.returncode:
        raise RuntimeError((p.stdout + p.stderr)[-1500:])


def make(key, out, name, res="1080p", samples=16, fps=30, engine="EEVEE", rounds=None, log=print):
    from make import encoder, ffmpeg, find_blender, mux
    from sims import notes
    out = os.path.abspath(out)
    W, H = RES[res]
    work = os.path.join(out, "_work_" + name)
    import shutil
    shutil.rmtree(work, ignore_errors=True)                  # parts of an older drawing must never be mixed in
    os.makedirs(work, exist_ok=True)
    ks, lab = LS.levels(key)
    ks = ks if rounds is None else [ks[i] for i in rounds]
    t0, R = time.time(), []
    for i, k in enumerate(ks):
        R.append(play(key, k, os.path.join(work, f"r{i}")))
        log(f"  {name}: {LS.words(lab, k)}  {R[-1]['frames'] / fps:.1f}s, {len(set(R[-1]['same']))} pictures, deepest {R[-1]['deep']:.2f}")
    silent = os.path.join(work, "silent.mp4")
    enc = encoder(silent, W, H, fps, 15)
    thumbs, prev, still, worst = [], None, 0, 0
    for i, k in enumerate(ks):
        fd = os.path.join(work, f"f{i}")
        todo = [-1] + sorted(set(R[i]["same"]))
        job = dict(category="lab", scene=os.path.join(work, f"r{i}.json"), sim=os.path.join(work, f"r{i}.npz"), seed=1, fps=fps, res=[W, H], engine=engine,
                   samples=samples, motion_blur=False, look="AgX - Medium High Contrast", out=fd, crop=True, frame_list=todo)
        jp = os.path.join(work, f"job{i}.json")
        with open(jp, "w", encoding="utf-8") as f:
            json.dump(job, f)
        t = time.time()
        p = subprocess.run([find_blender(), "-b", "--factory-startup", "--python-exit-code", "1", "-P", os.path.join(HERE, "bl", "run.py"), "--", jp],
                           capture_output=True, text=True, errors="replace")
        if p.returncode:
            raise RuntimeError((p.stdout + p.stderr)[-1500:])
        log(f"  {name}: round {i + 1}/{len(ks)} drawn, {(time.time() - t) / len(todo):.2f} s a picture")
        with open(os.path.join(fd, "info.json"), encoding="utf-8") as f:
            box = json.load(f)["boxes"]
        stage = cv2.imread(os.path.join(fd, "f_-0001.png"))
        a, sh = label(stage, LS.words(lab, k))
        for f in range(R[i]["frames"]):
            g = R[i]["same"][f]
            c = cv2.imread(os.path.join(fd, f"f_{g:05d}.png"))
            im = stage.copy()
            x, y = round(box[g][0] * W), H - round(box[g][3] * H)
            h, w = c.shape[:2]
            m = np.ones((h, w), np.float32)                  # soft seam, except where the box ends at the picture's edge
            e = 12
            r = np.linspace(0, 1, e, dtype=np.float32)
            if x > 0:
                m[:, :e] *= r
            if x + w < W:
                m[:, -e:] *= r[::-1]
            if y > 0:
                m[:e] *= r[:, None]
            if y + h < H:
                m[-e:] *= r[::-1, None]
            m = m[..., None]
            im[y:y + h, x:x + w] = (c * m + im[y:y + h, x:x + w] * (1 - m) + .5).astype(np.uint8)
            if f in (int(R[i]["frames"] * .2), int(R[i]["frames"] * .5), int(R[i]["frames"] * .85)):
                thumbs.append(cv2.resize(im, (640, 360), interpolation=cv2.INTER_AREA))
            im = im * (1 - sh)
            im = im * (1 - a) + 255 * a
            im = im.astype(np.uint8)
            still = still + 1 if prev is not None and g == R[i]["same"][max(0, f - 1)] and f else 0
            worst = max(worst, still)
            prev = g
            enc.stdin.write(im[..., ::-1].tobytes())
    enc.stdin.close()
    enc.wait()
    wav = os.path.join(work, "a.wav")
    lufs = notes.master(ffmpeg(), sound(R, fps, LS.mix(key)), wav)
    final = os.path.join(out, name + ".mp4")
    lufs = join(silent, wav, final)
    cv2.imwrite(os.path.join(out, name + "_rounds.jpg"), np.vstack([np.hstack(thumbs[j:j + 3]) for j in range(0, len(thumbs), 3)]))
    if rounds is None:
        import lab_thumb
        lab_thumb.make(key, work, os.path.join(out, name + "_thumbnail.jpg"))
    rep = dict(key=key, seconds=round(sum(r["frames"] for r in R) / fps, 1), res=res, longest_still_s=round(worst / fps, 1), deepest=round(float(max(r["deep"] for r in R)), 2),
               sound=str(lufs), minutes_to_make=round((time.time() - t0) / 60, 1))
    with open(os.path.join(out, name + ".json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1)
    log(f"DONE {name} {rep}")
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("key")
    ap.add_argument("out")
    ap.add_argument("name")
    ap.add_argument("--res", default="1080p")
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--rounds")
    a = ap.parse_args()
    make(a.key, a.out, a.name, a.res, a.samples, rounds=[int(x) for x in a.rounds.split(",")] if a.rounds else None, log=lambda m: print(m, flush=True))
