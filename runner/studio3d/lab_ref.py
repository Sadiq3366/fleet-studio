"""Learns the IDEA of a 3D physics video from its YouTube link: no download, no AI service.

YouTube's own small preview pictures (one every few seconds) show the words of the video ("Softness 25%",
"Viscosity 100", "1,000 Brushes"). Tesseract (free) reads them. They tell which setting every scene changes, how many
rounds it has and how long it runs. -> recipe {scenes: [{kind, levels, seconds, colour}], ...}
Taken over: kind of action, number of rounds, speed. Never: pictures, objects' looks, colours, order, words, sound.
  python lab_ref.py https://www.youtube.com/watch?v=... [recipe.json]"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "sims"))
import urlref  # noqa: E402

KINDS = [(r"visc|fluid|liquid|thick|honey|water|melt", "liquid"), (r"brush|hair|\bfur|bristl|spike|grass", "hair"), (r"magnet", "magnet"), (r"soft|stiff|hard|jelly|elastic", "soft"),
         (r"cube|block|brick|faces?\b", "cubes"), (r"ball|marble|sphere|bead", "balls"), (r"rpm|speed|m/s|km/h|\bmph", "speed"), (r"grav|moon|mars|jupiter", "gravity"),
         (r"\d\s?k?g\b|\bweight|\bton", "weight"), (r"\d\s?m\b", "size"), (r"met(?:er|re)|\bcm\b|height|size", "size")]


MATERIAL = r"\b(silk|slime|rubber|chain|sand|lava|beer|lotion|acid|obsidian|steel|iron|metal|water|grass|glass|wood|honey|jelly|paper|ice|gold|cloth|leather|concrete|stone|plastic|foam|clay|mud|oil|milk)\b"
SHAPE = r"\b(cube|sphere|torus|ring|cylinder|cone|capsule|pyramid|ball)\b"


def _text(masks):
    """the words in black on white pictures. Windows: its own text reader; Linux: tesseract"""
    tmp = tempfile.mkdtemp(prefix="ref_")
    try:
        for i, m in enumerate(masks):
            cv2.imwrite(os.path.join(tmp, f"{i:05d}.png"), cv2.copyMakeBorder(255 - cv2.GaussianBlur(m, (5, 5), 0), 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255))
        if os.name == "nt":
            p = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", os.path.join(HERE, "ocr.ps1"), "-dir", tmp],
                               capture_output=True, text=True, errors="replace", timeout=300)
            if p.returncode:
                raise RuntimeError("the Windows text reader failed: " + p.stderr[-300:])
            got = dict(x.split("\t", 1) for x in p.stdout.splitlines() if "\t" in x)
            return [got.get(f"{i:05d}.png", "") for i in range(len(masks))]
        if not shutil.which("tesseract"):
            raise RuntimeError("tesseract is not installed")
        return [" ".join(subprocess.run(["tesseract", os.path.join(tmp, f"{i:05d}.png"), "-", "--psm", "11"], capture_output=True, text=True,
                                        errors="replace").stdout.split()) for i in range(len(masks))]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def words(imgs):
    """the words in the upper part of every preview picture (left or middle), read in two ways: very bright letters, and letters
    brighter than what is around them (small, grey or yellow words). -> per picture the better reading"""
    A, B = [], []
    for img in imgs:
        h, w = img.shape[:2]
        c = cv2.resize(img[:int(h * .30), :int(w * .72)], None, fx=5 * 320 / w, fy=5 * 320 / w, interpolation=cv2.INTER_CUBIC)
        A.append(cv2.inRange(c, (222, 222, 222), (255, 255, 255)))
        g = c[:int(c.shape[0] * .74), :, :2].min(2)          # without blue: yellow counts as bright
        B.append(((cv2.morphologyEx(g, cv2.MORPH_TOPHAT, np.ones((41, 41), np.uint8)) > 70) * 255).astype(np.uint8))
    out = []
    for a, b in zip(_text(A), _text(B)):
        ra, rb = read(a), read(b)
        # a name found in a reading ("Viscosity") without its number loses against the reading with the number
        out.append(a if ra and (not rb or not isinstance(ra[1], str)) else b if rb else a)
    return out


VOCAB = ["viscosity", "elasticity", "softness", "soft", "brushes", "cubes", "faces", "grass", "balls", "thickness", "stiffness", "gravity", "spheres"]


def _mend(low):
    """letters the text reader mixed up: "Vjscosity 096" -> "viscosity 0%" """
    import difflib
    out = []
    for t in low.split():
        if len(t) > 3 and sum(q.isalpha() for q in t) > .6 * len(t) and t not in VOCAB:
            t = next(iter(difflib.get_close_matches(re.sub(r"[^a-z]", "", t), VOCAB, 1, .66)), t)
        out.append(t)
    low = re.sub(r"(?<=\d)k9\b", "kg", " ".join(out))
    low = re.sub(r"\b([1-9]) (?=[\do][\do,.]*\b)", r"\1", low)      # "1 0" -> "10", "1 oo,ooo" -> "1oo,ooo"
    return re.sub(r"\b(\d{0,2}0|\d{1,2})(?:96|9b|o/o)(?=\s|$)", r"\1%", low) if re.search(r"visc|elast|soft|thick|stiff", low) else low


def read(text):
    """-> (kind, level) or None"""
    low = re.sub(r"(?<=\d)\s?[,.;']\s?(?=[\doO]{3}\b)", "", _mend(text.lower()))
    low = re.sub(r"(?<=\d)[o]+", lambda q: "0" * len(q[0]), low)
    n = re.search(r"(?:soft\w*|visc\w*|fluid\w*|thick\w*|stiff\w*|elast\w*)\D{0,3}(\d+)", low)
    if n:                                                    # "(500 Brushes) Softness 50%": the big word counts; a % sign may be read as digits
        v = n[1] if int(n[1]) <= 100 else next((n[1][:k] for k in (3, 2, 1) if int(n[1][:k]) in (0, 5, 10, 20, 25, 30, 40, 50, 60, 70, 75, 80, 90, 100)), n[1][:2])
        fur = re.search(r"brush|hair", low)
        return ("hair+soft" if fur else "liquid" if re.search(r"visc|fluid|thick", n[0]) else "soft"), float(v)
    n = re.search(r"\d+(?:\.\d+)?", low)
    for rx, kind in KINDS:
        if re.search(rx, low) and (n or kind == "gravity"):
            return kind, float(n[0]) if n else 0.0
    if not n:                                                # rounds with names instead of numbers: "Silk", "Rubber" / "Cube", "Torus"
        for rx, kind in ((SHAPE, "shape"), (MATERIAL, "material")):
            q = re.search(rx, low)
            if q:
                return kind, q[1]
    return None


def from_file(mp4, every=2.0):
    """a video file instead of the link: more pictures, larger words"""
    c = cv2.VideoCapture(mp4)
    fps, n = c.get(cv2.CAP_PROP_FPS) or 30, int(c.get(cv2.CAP_PROP_FRAME_COUNT))
    out, want, i = [], 0.0, 0
    while c.grab():
        if i >= want:
            ok, f = c.retrieve()
            if ok:
                out.append((i / fps, cv2.resize(f, (640, 360), interpolation=cv2.INTER_AREA)[:, :, ::-1].copy()))
            want += every * fps
        i += 1
    return dict(title=os.path.splitext(os.path.basename(mp4))[0], seconds=int(n / fps)), out


def analyse(url, log=print, info=None):
    if os.path.isfile(url):
        info, F = from_file(url)
    else:
        m = urlref.ID.search(url)
        if not m:
            raise RuntimeError("not a YouTube video link")
        info = info or urlref.page(m.group(1))
        F = urlref.storyboard_frames(info["storyboard"], info["seconds"], log) if info.get("storyboard") else []
    if len(F) < 10:
        raise RuntimeError(f"YouTube shows only {len(F)} preview pictures of this video")
    T = words([f for _, f in F])
    seen = [(t, read(x), f) for (t, f), x in zip(F, T)]
    scenes, step = [], F[1][0] - F[0][0]
    for t, r, f in seen:
        if not r:
            continue
        s = scenes[-1] if scenes else None
        if not s or r[0] != s["kind"] or (isinstance(r[1], float) and r[1] < s["levels"][-1]):      # another setting, or it starts again: a new scene
            scenes.append(s := dict(kind=r[0], levels=[r[1]], start=round(t, 1), n=0, sat=[], wall=[]))
        if r[1] != s["levels"][-1] and not (isinstance(r[1], str) and r[1] in s["levels"]):
            s["levels"].append(r[1])
        s["wall"].append(cv2.resize(f, (16, 9), interpolation=cv2.INTER_AREA)[3:6, [0, 1, 14, 15]].reshape(-1, 3).mean(0))
        s["n"] += 1
        h = cv2.cvtColor(f[:, :, ::-1].copy(), cv2.COLOR_BGR2HSV)
        q = h[..., 0][(h[..., 1] > 130) & (h[..., 2] > 50)]
        if len(q) > 40:
            s["sat"].append(int(np.bincount(q, minlength=180).argmax()) * 2)
    for s in scenes:
        s["seconds"] = round(s.pop("n") * step, 1)
        q = s.pop("sat")
        s["hue"] = int(np.median(q)) if q else None
        s["wall"] = [int(x) for x in np.median(s["wall"], 0)]
    scenes = [s for s in scenes if s["seconds"] >= 2 * step or len(s["levels"]) > 1]
    out = []                                                 # a misread number ("1,000" as "1") must not start a new scene
    for s in scenes:
        q = out[-1] if out else None
        same = q and isinstance(s["levels"][0], float) and isinstance(q["levels"][0], float) and s["kind"].split("+")[0] == q["kind"].split("+")[0] and s["start"] - q["start"] - q["seconds"] < 2.5 * step
        if same and s["seconds"] < 16 and q["seconds"] < 20 and min(s["levels"]) > 0 and s["kind"] == "hair":
            q["levels"] += [v for v in s["levels"] if v > q["levels"][-1]]
            q["seconds"] = round(q["seconds"] + s["seconds"], 1)
        elif same and s["seconds"] < 8:
            q["seconds"] = round(q["seconds"] + s["seconds"], 1)
            q["levels"] += [v for v in s["levels"] if v > q["levels"][-1]]
        else:
            out.append(s)
    scenes = out
    W = np.array([s.pop("wall") for s in scenes], float).reshape(-1, 3)
    studios = int(len({tuple((w // 48).astype(int)) for w in W}))   # one studio, or another wall colour in (almost) every scene
    if len(scenes) < 3:
        raise RuntimeError("the words in this video are not readable, or it has none")
    ok = sum(1 for _, r, _ in seen if r)
    kinds = {k: sum(s["kind"] == k for s in scenes) for k in dict.fromkeys(s["kind"] for s in scenes)}
    log(f"== reference: {info['title']} ({info['seconds'] // 60}:{info['seconds'] % 60:02d}); {ok} of {len(F)} pictures read, {len(scenes)} scenes, {kinds}")
    for s in scenes:
        log(f"   {int(s['start'] // 60)}:{int(s['start'] % 60):02d} {s['kind']:8s} {s['levels']}  {s['seconds']} s")
    return dict(source=info["title"], studios=studios, url=url, seconds=info["seconds"], kinds=kinds, scenes=scenes,
                scene_seconds=float(np.median([s["seconds"] for s in scenes])), read=round(ok / len(F), 2))


def from_words(title, text="", log=print):
    """only the title and description of the reference are known: the kinds of scenes they name"""
    low, scenes = (title + "\n" + text).lower(), []
    rules = KINDS + [(r"glass|break|shatter|smash|crush|destr", "glass"), (r"material", "material"), (r"shape", "shape"), (r"gear|machine|roller|spin|rotat", "speed"),
                     (r"paint|slime|honey|lava|pour", "liquid"), (r"rigid|domino|tower", "cubes")]
    for rx, k in rules:
        n = min(4, len(re.findall(rx, low)))
        scenes += [dict(kind=k, levels=[0, 1, 2, 3], seconds=20.0, hue=None)] * n
    if len({s["kind"] for s in scenes}) < 2:                 # one word is not a plan: mix the usual kinds in
        scenes += [dict(kind=k, levels=[0, 1, 2, 3], seconds=20.0, hue=None) for k in ("soft", "liquid", "balls", "hair", "glass", "speed")]
    kinds = {k: sum(s["kind"] == k for s in scenes) for k in dict.fromkeys(s["kind"] for s in scenes)}
    log(f"== reference (title and description only): {title[:80]} -> {kinds}")
    return dict(source=title, seconds=0, kinds=kinds, scenes=scenes, scene_seconds=20.0, read=0)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    r = analyse(sys.argv[1])
    if len(sys.argv) > 2:
        json.dump(r, open(sys.argv[2], "w", encoding="utf-8"), indent=1)
