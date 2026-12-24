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

KINDS = [(r"visc|fluid|liquid|thick|honey|water|melt", "liquid"), (r"brush|hair|\bfur|bristl|spike", "hair"), (r"magnet", "magnet"), (r"soft|stiff|hard|jelly|elastic", "soft"),
         (r"cube|block|brick", "cubes"), (r"ball|marble|sphere|bead", "balls"), (r"rpm|speed|m/s|km/h|\bmph", "speed"), (r"grav|moon|mars|jupiter", "gravity"),
         (r"met(?:er|re)|\bcm\b|height|\bfaces?\b|size", "size")]


def words(img):
    """the white words in the upper part of one preview picture"""
    h, w = img.shape[:2]
    c = cv2.resize(img[:int(h * .30), :int(w * .5)], None, fx=5, fy=5, interpolation=cv2.INTER_CUBIC)
    m = 255 - cv2.GaussianBlur(cv2.inRange(c, (222, 222, 222), (255, 255, 255)), (5, 5), 0)
    p = os.path.join(tempfile.gettempdir(), f"ref_{os.getpid()}.png")
    cv2.imwrite(p, cv2.copyMakeBorder(m, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255))
    t = subprocess.run(["tesseract", p, "-", "--psm", "11"], capture_output=True, text=True, errors="replace").stdout
    return " ".join(t.split())


def read(text):
    """-> (kind, level) or None"""
    low = re.sub(r"(?<=\d),(?=\d{3})", "", text.lower())
    n = re.search(r"\d+(?:\.\d+)?", re.sub(r"\([^)]*\)", " ", low)) or re.search(r"\d+(?:\.\d+)?", low)
    for rx, kind in KINDS:
        if re.search(rx, low) and (n or kind == "gravity"):
            fur = kind != "hair" and re.search(r"brush|hair", low)
            return ("hair" if fur else kind), float(n[0]) if n else 0.0
    return None


def analyse(url, log=print, info=None):
    info = info or urlref.page(urlref.ID.search(url).group(1))
    F = urlref.storyboard_frames(info["storyboard"], info["seconds"], log) if info.get("storyboard") else []
    if len(F) < 10 or not shutil.which("tesseract"):
        raise RuntimeError(f"only {len(F)} preview pictures, or no tesseract")
    seen = [(t, read(words(f)), f) for t, f in F]
    scenes, step = [], F[1][0] - F[0][0]
    for t, r, f in seen:
        if not r:
            continue
        s = scenes[-1] if scenes else None
        if not s or r[0] != s["kind"] or r[1] < s["levels"][-1]:      # another setting, or it starts again: a new scene
            scenes.append(s := dict(kind=r[0], levels=[r[1]], start=round(t, 1), n=0, sat=[]))
        if r[1] != s["levels"][-1]:
            s["levels"].append(r[1])
        s["n"] += 1
        h = cv2.cvtColor(f[:, :, ::-1].copy(), cv2.COLOR_BGR2HSV)
        q = h[..., 0][(h[..., 1] > 130) & (h[..., 2] > 50)]
        if len(q) > 40:
            s["sat"].append(int(np.bincount(q, minlength=180).argmax()) * 2)
    for s in scenes:
        s["seconds"] = round(s.pop("n") * step, 1)
        q = s.pop("sat")
        s["hue"] = int(np.median(q)) if q else None
    scenes = [s for s in scenes if s["seconds"] >= 2 * step or len(s["levels"]) > 1]
    if len(scenes) < 3:
        raise RuntimeError("the words in this video are not readable, or it has none")
    ok = sum(1 for _, r, _ in seen if r)
    kinds = {k: sum(s["kind"] == k for s in scenes) for k in dict.fromkeys(s["kind"] for s in scenes)}
    log(f"== reference: {info['title']} ({info['seconds'] // 60}:{info['seconds'] % 60:02d}); {ok} of {len(F)} pictures read, {len(scenes)} scenes, {kinds}")
    for s in scenes:
        log(f"   {int(s['start'] // 60)}:{int(s['start'] % 60):02d} {s['kind']:8s} {s['levels']}  {s['seconds']} s")
    return dict(source=info["title"], url=url, seconds=info["seconds"], kinds=kinds, scenes=scenes,
                scene_seconds=float(np.median([s["seconds"] for s in scenes])), read=round(ok / len(F), 2))


if __name__ == "__main__":
    r = analyse(sys.argv[1])
    if len(sys.argv) > 2:
        json.dump(r, open(sys.argv[2], "w", encoding="utf-8"), indent=1)
