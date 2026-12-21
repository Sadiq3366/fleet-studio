"""Satisfying physics simulation compilations: 8-10 minutes of new simulations every time, plus 2 Shorts and a thumbnail.

  python runner/sims/make.py --minutes 9 --out out/sims            full video + 2 Shorts + thumbnail + meta.json
  python runner/sims/make.py --minutes 1 --only rings,split         quick test of some sims
  python runner/sims/make.py --list                                 the sims there are

The cloud runner (fleet.py, channel style "sims") calls produce() and uploads the result.
"""
import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import audio  # noqa: E402
import draw  # noqa: E402
from scenes import SIMS as CLASSIC  # noqa: E402
from fillers import FILLERS  # noqa: E402
from fillers2 import FILLERS2  # noqa: E402
import mixer  # noqa: E402
import stories  # noqa: E402
import games  # noqa: E402,F401  (adds the new mechanics to stories.STORIES)

SIMS = {**CLASSIC, **{c.key: c for c in FILLERS + FILLERS2}}
# too empty or too slow next to the new ones: never planned, only made on request (--only)
RETIRED = {"grow", "poly", "sand", "war", "blades", "bricks", "pendulum", "fill", "levels",
           "rings", "spin", "galton", "press"}
SECOND = {"eater", "domino", "destroy"}                                                      # older ones: less often



def new_sim(key, seed):
    """a hand-made simulation ("saw") or an invented one ("mix|laser|x3|ufo|dice||autumn|octagon")"""
    if key.startswith("st|"):
        return stories.make(key, seed)
    return mixer.Mix(key, seed) if key.startswith("mix|") else SIMS[key](seed)


def is_star(key):
    """good enough for title + thumbnail (ends colourful and completely full)"""
    if key.startswith("st|"):
        return stories.STORIES[key.split("|")[1]].star
    return key.split("|")[2] != "evolve" if key.startswith("mix|") else key in FAVOURITES


def key_tags(key):
    if key.startswith("st|"):
        q = key.split("|")
        return [q[1]] + [stories.word(a) for a in q[2].split("-") if a in stories.cast.CAST or a in mixer.OBJECTS][:2]
    if not key.startswith("mix|"):
        return KEY_TAGS.get(key, [])
    m = mixer.parse(key)
    return [mixer.MACHINES[m["a"]].name.lower(), mixer.OBJECTS[m["o"]][1]]


FAVOURITES = ["saw", "bumper", "laser", "crusher", "flip", "pins", "balloon", "bands", "split", "trillion", "pour", "merge",
              "paint", "layers", "popcorn"]                  # end completely full: title + thumbnail
ADJ = ["Most Satisfying", "Most Satisfying", "Most Mesmerizing", "Oddly Satisfying", "Most Relaxing"]
KIND = ["Physics Simulations", "Simulations", "2D Physics Simulations", "Physics Simulations"]
BASE_TAGS = ["satisfying", "satisfying video", "oddly satisfying", "physics simulation", "satisfying simulations",
             "2d physics", "bouncing ball", "every bounce", "relaxing video", "asmr", "simulation", "satisfying sounds",
             "mesmerizing", "no talking", "relax", "study", "ball simulation", "satisfying compilation"]
KEY_TAGS = {"split": ["ball multiplies", "every bounce doubles"], "press": ["hydraulic press", "crushing"],
            "rings": ["escape the rings", "ball escape"], "poly": ["triangle to circle", "geometry"],
            "eater": ["ball eats balls"], "spin": ["spinning hexagon", "balls escape"], "sand": ["rainbow sand", "hourglass"],
            "galton": ["galton board", "bell curve", "plinko"], "war": ["color war", "territory war"],
            "blades": ["survival", "spinning blades"], "bricks": ["brick breaker"], "pendulum": ["pendulum wave"],
            "grow": ["string art", "growing ball"], "fill": ["rainbow balls", "how many balls fit"],
            "domino": ["dominoes", "domino effect"], "destroy": ["destruction", "castle destruction"],
            "levels": ["ball levels", "every level doubles"],
            "saw": ["saw", "1 ball"], "bumper": ["bumpers", "ball doubles"], "laser": ["laser cutting"],
            "crusher": ["crusher", "crushing balls"], "flip": ["hourglass"], "pins": ["bowling", "strike"],
            "paint": ["rainbow paint", "100 percent"], "gears": ["gears"], "balloon": ["balloon pop"],
            "merge": ["merge", "watermelon game"], "cells": ["cells", "bacteria"], "popcorn": ["popcorn"],
            "bands": ["rubber bands", "watermelon explosion"], "wheel": ["triangle to circle", "wheel"],
            "pour": ["rainbow balls", "how many balls fit"], "trillion": ["1 trillion", "doubling", "big numbers"],
            "turf": ["color war", "territory war"], "layers": ["100 layers", "layers"]}


def ffmpeg():
    return shutil.which("ffmpeg") or "ffmpeg"


# ------------------------------------------------------------------ one clip
def still(sim):
    """the simulation as it looks right now, drawn again in 4K without any text: source for a sharp thumbnail."""
    c = draw.Canvas("16:9", res="4k")
    c.begin()
    sim.draw(c)
    sim.draw_fx(c)
    c.glow(sim.glow_gain)
    return c.img


def render_clip(job):
    """render one simulation to an mp4 (no sound) + wav; returns what happened in it."""
    key, seed, aspect, fps = job["key"], job["seed"], job["aspect"], job["fps"]
    mixer.STYLE = job.get("style") or "glow"
    sim = new_sim(key, seed)
    if job.get("max_seconds"):
        sim.max_t = min(sim.max_t, job["max_seconds"] - sim.hold - 0.6)
    cv = draw.Canvas(aspect, watermark=job.get("watermark", ""), res=job.get("res", "1080p"))
    L = cv.L
    # high quality: flat colours + thousands of tiny moving dots need bits (YouTube re-encodes anyway, give it detail)
    cmd = [ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{L.W}x{L.H}",
           "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264", "-preset", job.get("preset") or ("veryfast" if L.W * L.H > 4e6 else "medium"),
           "-tune", "animation", "-crf", str(job.get("crf", 16)), "-pix_fmt", "yuv420p", "-g", str(fps * 2),
           "-bf", "2", "-threads", "2", job["out"]]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    dt = 1.0 / fps
    frames, fade_in, tail_n, tail = 0, max(1, int(0.15 * fps)), max(1, int(0.5 * fps)), None
    grabbed = start_img = None
    prev, frozen, frozen_max, first_count = None, 0.0, 0.0, None           # quality check: frozen stretches, counter
    limit = int((sim.max_t + sim.hold + 6) * fps)
    t0 = time.time()
    try:
        while True:
            frames += 1
            if tail is not None:                              # the finished picture shatters
                tail -= 1
                cv.shatter((tail_n - tail) / fps, tail_n / fps)
                p.stdin.write(cv.img.tobytes())
                if tail <= 0:
                    break
                continue
            sim.frame(dt)
            cv.begin()
            sim.draw(cv)
            sim.draw_fx(cv)
            cv.glow(sim.glow_gain)
            cv.quake(getattr(sim, "shake", 0.0), sim.t)
            if job.get("grab") and start_img is None and sim.t >= sim.thumb_start:
                start_img = still(sim)                     # the beginning: left half of the thumbnail
            if job.get("grab") and grabbed is None and ((not sim.live and sim.t - sim.done_at >= 1.2) or (sim.live and sim.thumb_ready())):
                grabbed = still(sim)                          # the climax, before the banner: thumbnail picture
            if frames % 15 == 0 and sim.live:
                small = cv2.cvtColor(cv2.resize(cv.img, (192, 108), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY).astype(np.int16)
                if prev is not None:                           # frozen = not even one small ball moved
                    frozen = frozen + 15 * dt if (np.abs(small - prev) > 18).sum() < 2 else 0.0
                    frozen_max = max(frozen_max, frozen)
                prev = small
            cnt = sim.counter()
            first_count = first_count if first_count is not None else cnt
            cv.hook(sim.hook, sim.accent)
            cv.counter(cnt, sim.accent)
            if sim.banner_txt and sim.done_at is not None:
                cv.banner(sim.banner_txt, sim.accent, sim.t - sim.done_at)
            if job.get("label"):
                cv.corner(job["label"])
            cv.fade(min(1.0, frames / fade_in))
            p.stdin.write(cv.img.tobytes())
            if sim.finished or frames >= limit:
                tail = tail_n
                sim.trk.fx(sim.t, "shatter", 0.45, 0.0)
    finally:
        p.stdin.close()
        p.wait()
    if p.returncode:
        raise RuntimeError(f"ffmpeg failed for {key}")
    dur = frames / fps
    track = audio.render(sim.trk, dur, fade_out=0.25)
    audio.write_wav(job["wav"], track)
    if job.get("grab"):
        if grabbed is None:
            grabbed = still(sim)
        cv2.imwrite(job["grab"], cv2.cvtColor(grabbed, cv2.COLOR_RGB2BGR))
        if start_img is not None:
            cv2.imwrite(job["grab"].replace(".png", "_start.png"), cv2.cvtColor(start_img, cv2.COLOR_RGB2BGR))
    info = sim.info()
    info["qc"] = {"still": round(frozen_max, 1), "ending": "timeout" if (sim.done_at or 0) >= sim.max_t - 1e-3 else "done",
                  "counter_changed": first_count != sim.counter(), "family": family(key)}
    info.update(key=key, seed=seed, frames=frames, duration=dur, out=job["out"], wav=job["wav"], fps=fps,
                render_s=round(time.time() - t0, 1), grab=job.get("grab"))
    return info


def run_jobs(jobs, procs, log, deadline=None):
    """render clips in parallel; after `deadline` (time.time()) no new clip is started."""
    if procs <= 1 or len(jobs) == 1:
        res = []
        for j in jobs:
            if deadline and time.time() > deadline and res:
                log("  time budget used up - finishing with the clips that are ready")
                break
            try:
                res.append(render_clip(j))
            except Exception as e:                           # noqa: BLE001 - one bad clip must not cost the whole video
                log(f"  {j['key']} failed, skipped: {e}")
                continue
            log(f"  {j['label'] or j['key']}: {res[-1]['key']} {res[-1]['duration']:.1f}s (render {res[-1]['render_s']}s)")
        return res
    res = [None] * len(jobs)
    with ProcessPoolExecutor(max_workers=procs) as ex:
        futs = {ex.submit(render_clip, j): i for i, j in enumerate(jobs)}
        for f in as_completed(futs):
            i = futs[f]
            if f.cancelled():
                continue
            if deadline and time.time() > deadline:
                n = sum(x.cancel() for x in futs)
                if n:
                    log(f"  time budget used up - {n} clips not started")
            try:
                res[i] = f.result()
            except Exception as e:                           # noqa: BLE001
                log(f"  clip {i + 1}/{len(jobs)} {jobs[i]['key']} failed, skipped: {e}")
                continue
            log(f"  clip {i + 1}/{len(jobs)} {res[i]['key']}: {res[i]['duration']:.1f}s (render {res[i]['render_s']}s)")
    return [r for r in res if r]


# ------------------------------------------------------------------ planning
# what kind of action a clip is: a video shows many different families, not one mechanic with other objects
FAMILY = {"chase": "chase", "mission": "shooter", "dig": "dig", "slice": "cut", "sculpture": "destroy", "rainbow": "chaos",
          "floors": "smash", "eater": "eater", "scale": "weigh", "freeze": "escape", "race": "race", "blender": "cut",
          "microwave": "destroy", "core": "escape", "shell": "break", "paint": "territory", "stamp": "pattern", "rotor": "machine",
          "fire": "spread",
          "split": "doubling", "trillion": "doubling", "wheel": "polygon", "turf": "territory", "paint_hm": "territory",
          "cells": "territory", "eater_hm": "eater", "domino": "chain", "destroy_hm": "destroy", "gears": "machine",
          "bands": "destroy", "merge": "merge"}
MAX_FILL = 3                                                  # container-filling clips per video


def family(key):
    if key.startswith("mix|"):
        return "fill"
    if key.startswith("st|"):
        return FAMILY.get(key.split("|")[1], key.split("|")[1])
    return FAMILY.get(key + "_hm", FAMILY.get(key, "fill"))


def order(rng, keys, before=None):
    """no two clips of the same family (or two fill clips) next to each other; before = the clip already in front"""
    left, out = list(keys), []
    rng.shuffle(left)
    while left:
        prev = out[-1] if out else before
        ok = [k for k in left if not prev or family(k) != family(prev)]
        k = ok[0] if ok else left[0]
        left.remove(k)
        out.append(k)
    return out


def plan_new(rng, n, mem, taken=()):
    """n simulations nobody has seen, as many different families as possible:
    stories and games (each template once, each family once if it can be), at most 3 filling clips, one hand-made kind."""
    fam = {}
    for k in taken:
        fam[family(k)] = fam.get(family(k), 0) + 1
    out = []
    if not taken:
        fresh = [k for k in SIMS if k not in RETIRED and "k:" + k not in mem.d["last"] and family(k) != "fill"]
        fresh = [k for k in fresh if family(k) not in {FAMILY.get(t) for t in stories.STORIES}] or fresh
        for k in rng.sample(fresh, min(1, len(fresh), n // 6)):
            out.append(k)
            fam[family(k)] = fam.get(family(k), 0) + 1
    fills = max(0, MAX_FILL - fam.get("fill", 0))
    cand = stories.plan(rng, len(stories.STORIES), mem, taken)    # one per template, longest rested first
    for cap in (1, 2, 3):
        for k in list(cand):
            if len(out) >= n - min(fills, max(1, n // 6)):
                break
            if fam.get(family(k), 0) < cap and (cap == 1 or k not in out):
                out.append(k)
                cand.remove(k)
                fam[family(k)] = fam.get(family(k), 0) + 1
    if len(out) < n - fills:                                  # every template is in the video already: other casts of
        seen = set(taken) | set(out)                          # templates whose family is there only once (never fill clips)
        more = [k for t in stories.STORIES for k in stories.all_keys(t) if k not in seen and mem.d["rules"].get(k, 0) == 0]
        rng.shuffle(more)
        for k in more:
            if len(out) >= n - fills:
                break
            if fam.get(family(k), 0) < 2 and k.split("|")[1] not in {q.split("|")[1] for q in out}:
                out.append(k)
                fam[family(k)] = fam.get(family(k), 0) + 1
    out += [mixer.key_of(m) for m in mixer.invent(rng, max(min(fills, n - len(out)), n - len(out)), mem, taken)]   # never a short video
    return order(rng, out, taken[-1] if taken else None)


def free_gb():
    """free memory in GB (Windows and Linux, no extra package); 99 if unknown"""
    try:
        if os.name == "nt":
            import ctypes

            class M(ctypes.Structure):
                _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong), ("tot", ctypes.c_ulonglong), ("avail", ctypes.c_ulonglong),
                            ("a", ctypes.c_ulonglong), ("b", ctypes.c_ulonglong), ("c", ctypes.c_ulonglong), ("d", ctypes.c_ulonglong),
                            ("e", ctypes.c_ulonglong)]
            m = M()
            m.l = ctypes.sizeof(M)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return m.avail / 2 ** 30
        with open("/proc/meminfo") as f:
            return int(next(x for x in f if x.startswith("MemAvailable")).split()[1]) / 2 ** 20
    except Exception:  # noqa: BLE001
        return 99.0


def plan_reference(rng, n, mem, taken, rec):
    """Reference mode: for every family the analysis recognised (confidence 0.8+), one of OUR mechanics of that family;
    the sections it could not recognise are filled with the most different new clips (plan_new). Order is our own."""
    used = {family(k) for k in taken}
    want = [s for s in rec.get("sections_ours", []) if s]
    out = []
    cand = stories.plan(rng, len(stories.STORIES), mem, list(taken))
    for ours in want:
        if len(out) >= n:
            break
        if ours == ["mix"] or "mix" in ours[:1]:
            if sum(family(k) == "fill" for k in list(taken) + out) < MAX_FILL:
                out += [mixer.key_of(m) for m in mixer.invent(rng, 1, mem, list(taken) + out)]
            continue
        for t in ours:
            k = next((c for c in cand if c.split("|")[1] == t and c not in out), None)
            if k and family(k) not in used:
                out.append(k)
                used.add(family(k))
                cand.remove(k)
                break
    rest = plan_new(rng, n - len(out), mem, list(taken) + out) if n > len(out) else []
    return order(rng, out + rest, taken[-1] if taken else None)


def plan(rng, n, only=None, avoid=()):
    """n different simulation types. A type is never used twice in one video, so this can return fewer than n."""
    left = [k for k in (only or SIMS) if k in SIMS and k not in avoid and (only or k not in RETIRED)]
    out = []
    while left and len(out) < n:
        k = rng.choices(left, weights=[SIMS[c].weight * (0.5 if c in SECOND else 1.0) for c in left])[0]
        left.remove(k)
        out.append(k)
    return out


def mmss(t):
    t = int(t)
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60:02d}:{t % 60:02d}"


# ------------------------------------------------------------------ thumbnail
def _half(png, w, h):
    """the middle of a clean 4K frame, zoomed so the arena fills one half of the thumbnail."""
    img = cv2.cvtColor(cv2.imread(png), cv2.COLOR_BGR2RGB)
    H, W = img.shape[:2]
    ch = int(H * 0.985)
    cw = int(ch * w / h)
    y, x = (H - ch) // 2, (W - cw) // 2
    q = cv2.resize(img[y:y + ch, x:x + cw], (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
    q = np.clip(q * 1.4 - cv2.GaussianBlur(q, (0, 0), 1.2) * 0.4, 0, 255)                   # crisp edges
    grey = q.mean(2, keepdims=True)
    return np.clip((grey + (q - grey) * 1.15) * 1.08, 0, 255).astype(np.uint8)               # richer colours


def _fit_text(markup, size, maxw):
    while size > 60:
        t = draw.text_image(markup, size, 99999, stroke=max(10, size // 9))
        if t.shape[1] <= maxw:
            break
        size -= 6
    on = np.nonzero(t[..., 3].max(1))[0]                              # no empty rows above and below the letters
    return t[on[0]:on[-1] + 1]


def _vivid(png):
    """how colourful and full a climax picture is (only strong pictures become the thumbnail)."""
    img = cv2.imread(png) if png else None
    if img is None:
        return 0.0
    w = img.shape[1]
    img = img[:, w // 2 - w // 4:w // 2 + w // 4]
    hsv = cv2.cvtColor(cv2.resize(img, (200, 220), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV).astype(np.float32)
    return float((hsv[..., 1] * hsv[..., 2]).mean() / 255)


def thumbnail(src_png, words, out, seed=0, before=None, start_png=None):
    """1920x1080, two halves: how it started (white words) | how it ended (yellow words)."""
    draw.use_inter()
    W, H = 1920, 1080
    left = start_png if start_png and os.path.isfile(start_png) else src_png
    canvas = np.hstack([_half(left, W // 2, H), _half(src_png, W // 2, H)]).copy()
    a = _fit_text("{#ffffff}" + (before or "START") + "{}", 168, 850)
    b = _fit_text("{#ffd90a}" + words + "{}", 168, 850)
    for t, x in ((a, W // 4), (b, 3 * W // 4)):
        draw.blit(canvas, t, x - t.shape[1] // 2, 130 - t.shape[0] // 2)
    canvas[:, W // 2 - 5:W // 2 + 5] = 255
    q = 96
    while True:                                                       # YouTube takes thumbnails up to 2 MB
        cv2.imwrite(out, cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
        if os.path.getsize(out) < 1_900_000 or q <= 70:
            return out
        q -= 5


# ------------------------------------------------------------------ whole video
def produce(work, minutes=None, seed=None, fps=60, shorts=2, watermark="", procs=None, only=None, log=print,
            res="1080p", memory=None, style="glow", recipe=None):
    """-> {"main", "shorts", "thumb", "meta": {title, description, tags, short_titles, thumbnail_text}, "clips"}"""
    os.makedirs(work, exist_ok=True)
    mem = mixer.Memory(memory)                                # what earlier videos showed: nothing of it comes back
    seed = int(seed if seed is not None else random.SystemRandom().randrange(1, 2 ** 31))
    rng = random.Random(seed)
    asked = minutes
    if recipe:                                                # Reference mode: pacing and look follow the analysed video
        minutes = minutes or min(12.0, max(3.0, recipe["minutes"]))
        style = recipe.get("style", style)
        log(f"== reference recipe: {recipe['clips']} clips of ~{recipe['average_seconds']:.0f} s, style {style}, "
            f"recognised families {sorted({f for f in recipe['families'] if f != 'not identified'})}")
    minutes = float(minutes or rng.uniform(8.2, 9.8))
    target = minutes * 60
    procs = procs or max(1, int(min(8, os.cpu_count() or 2, free_gb() // {"1080p": 1.5, "1440p": 2.5, "4k": 5}.get(res, 1.0))))   # leave memory for the PC
    L = draw.layout("16:9", res)
    log(f"== sims: seed {seed}, target {minutes:.1f} min, {L.W}x{L.H} {fps} fps, {procs} parallel renders")
    clips, keys, made = [], [], 0                          # made: file numbers are never reused (dropped clips keep theirs)
    # cloud jobs are killed after 6 hours: stop starting clips in time to join, make the Shorts and upload
    t0, cloud = time.time(), bool(os.environ.get("GITHUB_ACTIONS"))
    stop_main, stop_shorts = (t0 + 3.6 * 3600, t0 + 4.4 * 3600) if cloud else (None, None)
    for attempt in range(4):
        have = sum(c["duration"] for c in clips)
        if clips and (have >= target - 20 or (stop_main and time.time() > stop_main)):
            break
        n = max(1, math.ceil((target - have) / (28 if only else 26)))
        if recipe and not attempt and not asked:
            n = max(n, min(recipe["clips"], math.ceil(target / max(15.0, recipe["average_seconds"]))))   # long references: what fits
        ks = (plan(rng, n, only, avoid=keys) if only else plan_reference(rng, n, mem, keys, recipe) if recipe
              else plan_new(rng, n, mem, keys))
        if not ks:
            log(f"  every simulation type was used once: the video stays at {have / 60:.1f} min instead of repeating")
            break
        jobs = []
        for k in ks:
            i = made + len(jobs)
            jobs.append({"key": k, "seed": rng.randrange(1, 2 ** 31), "aspect": "16:9", "fps": fps, "res": res,
                         "out": os.path.join(work, f"clip_{i:03d}.mp4"), "wav": os.path.join(work, f"clip_{i:03d}.wav"),
                         "grab": os.path.join(work, f"climax_{i:03d}.png"), "watermark": watermark, "label": "",
                         "style": style})
        log(f"  rendering {len(jobs)} clips: {', '.join(ks)}")
        for c in run_jobs(jobs, procs, log, stop_main):
            q = c.get("qc", {})
            if q.get("still", 0) > 4.5 or c["duration"] < 9 or not q.get("counter_changed", True):
                log(f"  quality check: {c['key']} dropped (frozen {q.get('still')} s, {c['duration']:.0f} s long, counter changed: {q.get('counter_changed')})")
                for f in (c.get("out"), c.get("wav")):
                    try:
                        os.remove(f)
                    except (OSError, TypeError):
                        pass
                continue
            clips.append(c)
        keys += ks
        made += len(jobs)
    if not clips:
        raise RuntimeError("every simulation clip failed to render")
    # trim if far too long (keep whole clips)
    while len(clips) > 3 and sum(c["duration"] for c in clips) - clips[-1]["duration"] >= target + 25:
        clips.pop()

    # the most impressive clip goes first (it names the video and makes the thumbnail)
    fav = [c for c in clips if is_star(c["key"])]
    fav.sort(key=lambda c: -_vivid(c.get("grab")))
    star = rng.choice(fav[:5]) if fav else clips[0]         # one of the strongest pictures: another headline every video
    clips.remove(star)
    clips.insert(0, star)

    log("== joining the clips")
    lst = os.path.join(work, "clips.txt")
    with open(lst, "w", encoding="utf-8") as f:
        for c in clips:
            f.write(f"file '{os.path.abspath(c['out']).replace(os.sep, '/')}'\n")
    silent = os.path.join(work, "video_silent.mp4")
    subprocess.run([ffmpeg(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", silent],
                   check=True)
    parts = []
    for c in clips:
        n = int(round(c["frames"] * audio.SR / c["fps"]))
        a = read_wav(c["wav"])
        a = a[:n] if len(a) >= n else np.vstack([a, np.zeros((n - len(a), 2), np.float32)])
        parts.append(a)
    wav = os.path.join(work, "video.wav")
    audio.write_wav(wav, np.vstack(parts))
    main = os.path.join(work, "video.mp4")
    mux(silent, wav, main)
    total = sum(c["duration"] for c in clips)
    log(f"  video: {len(clips)} simulations, {total / 60:.1f} min")

    # meta
    n = len(clips)
    head = star["headline"]
    title = ""
    for _ in range(12):
        title = f"{n} {rng.choice(ADJ)} {rng.choice(KIND)} ({head})"
        if len(title) <= 100:
            break
    if len(title) > 100:
        title = f"{n} Satisfying Simulations ({head})"[:100]
    chapters, t = [], 0.0
    for c in clips:
        chapters.append(f"{mmss(t)} {c['hook'].replace(chr(10), ' - ')}")
        t += c["duration"]
    desc = (f"{n} satisfying physics simulations in one video - every bounce plays a note.\n"
            f"Turn the sound on, relax, and guess the final count before it appears!\n\n"
            + "\n".join(chapters) +
            "\n\nAll simulations are made from scratch with code: real 2D physics, generated sound.\n\n"
            "#satisfying #simulation #physics #oddlysatisfying #asmr")
    tags = list(BASE_TAGS)
    for c in clips:
        for tg in key_tags(c["key"]):
            if tg not in tags:
                tags.append(tg)
    thumb_words = star["thumb"] or head
    thumb = thumbnail(star["grab"], star.get("thumb_after") or thumb_words, os.path.join(work, "thumbnail.jpg"), seed,
                      star.get("thumb_before"), star["grab"].replace(".png", "_start.png"))

    # Shorts: the same simulations again (same seed = same result), vertical, max 58 s
    short_paths, short_titles = [], []
    if shorts and stop_shorts and time.time() > stop_shorts:
        log("== no time left for Shorts")
    elif shorts:
        log("== vertical Shorts")
        pick = [star] + sorted(clips[1:], key=lambda c: (not is_star(c["key"]), rng.random()))
        seen, chosen = set(), []
        for c in pick:
            if c["key"] in seen:
                continue
            seen.add(c["key"])
            chosen.append(c)
            if len(chosen) >= shorts:
                break
        jobs = []
        for i, c in enumerate(chosen):
            jobs.append({"key": c["key"], "seed": c["seed"], "aspect": "9:16", "fps": fps, "max_seconds": 58, "res": res,
                         "out": os.path.join(work, f"short_{i + 1}_silent.mp4"),
                         "wav": os.path.join(work, f"short_{i + 1}.wav"), "watermark": watermark, "label": "", "style": style})
        for i, r in enumerate(run_jobs(jobs, procs, log)):
            out = os.path.join(work, f"short_{i + 1}.mp4")
            mux(r["out"], r["wav"], out)
            for f in (r["out"], r["wav"]):
                os.remove(f)
            short_paths.append(out)
            short_titles.append(f"{r['hook'].replace(chr(10), ' - ')} {r['emoji']}"[:90])
    meta = {"title": title, "description": desc, "tags": tags[:30], "short_titles": short_titles,
            "thumbnail_text": thumb_words, "seed": seed, "chapters": chapters}
    with open(os.path.join(work, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "clips": clips}, f, indent=1, ensure_ascii=False)
    for c in clips:                                       # keep only the finished files
        for k in ("out", "wav"):
            try:
                os.remove(c[k])
            except OSError:
                pass
    for p in [silent, wav]:
        try:
            os.remove(p)
        except OSError:
            pass
    if not only:
        mem.add([c["key"] for c in clips])
        log(f"  memory: {len(mem.d['rules']):,} rules and stories (of {len(mixer.RULES) + sum(len(stories.all_keys(t)) for t in stories.STORIES):,}) used in {mem.d['videos']} videos")
    log(f"  title: {title}")
    return {"main": main, "shorts": short_paths, "thumb": thumb, "meta": meta, "clips": clips}


def mux(video, wav, out):
    subprocess.run([ffmpeg(), "-y", "-loglevel", "error", "-i", video, "-i", wav, "-map", "0:v", "-map", "1:a",
                    "-af", "volume=-1.5dB,alimiter=limit=0.62:attack=1:release=60:level=disabled",   # AAC overshoots sharp hits by
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", out],
                   check=True)


def read_wav(path):
    import wave
    with wave.open(path, "rb") as w:
        data = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32767
    return data.reshape(-1, 2)


def load_recipe(path):
    """path of a report.json, or the report itself (reference.py / urlref.py)"""
    if isinstance(path, dict):
        rep = path
    else:
        with open(path, encoding="utf-8") as f:
            rep = json.load(f)
    r = dict(rep["recipe"])
    r["sections_ours"] = [s["ours"] for s in rep["sections"] if s["kind"] == "simulation"]
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--res", default="1080p", help="1080p | 1440p | 4k (native rendering)")
    ap.add_argument("--shorts", type=int, default=2)
    ap.add_argument("--procs", type=int, default=None)
    ap.add_argument("--only", default="")
    ap.add_argument("--watermark", default="")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(HERE)), "out", "sims"))
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--style", default="glow", help="dark | glow | world (look of the invented clips)")
    ap.add_argument("--recipe", default="", help="report.json from reference.py analyse: Reference mode")
    ap.add_argument("--url", default="", help="YouTube URL of a competitor video: learn from it (chapters + previews), make an original")
    a = ap.parse_args()
    if a.list:
        for k, c in SIMS.items():
            print(f"{k:10s} {c.__name__}")
        return
    out = os.path.join(a.out, time.strftime("%Y%m%d-%H%M%S"))
    r = produce(out, a.minutes, a.seed, a.fps, a.shorts, a.watermark, a.procs,
                [k.strip() for k in a.only.split(",") if k.strip()] or None, res=a.res,
                memory=os.path.join(a.out, "memory.json"), style=a.style, recipe=load_recipe(a.recipe) if a.recipe else load_recipe(__import__("urlref").analyse(a.url)) if a.url else None)
    print(json.dumps({k: r[k] for k in ("main", "shorts", "thumb")}, indent=1))
    print(r["meta"]["title"])


if __name__ == "__main__":
    main()
