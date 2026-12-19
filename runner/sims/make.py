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
from scenes import SIMS  # noqa: E402

FAVOURITES = ["split", "fill", "domino", "destroy", "sand", "press", "levels", "rings", "eater", "spin", "poly", "blades"]   # best for the title/thumbnail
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
            "levels": ["ball levels", "every level doubles"]}


def ffmpeg():
    return shutil.which("ffmpeg") or "ffmpeg"


# ------------------------------------------------------------------ one clip
def render_clip(job):
    """render one simulation to an mp4 (no sound) + wav; returns what happened in it."""
    key, seed, aspect, fps = job["key"], job["seed"], job["aspect"], job["fps"]
    sim = SIMS[key](seed)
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
    frames, fade_in, tail_n, tail = 0, max(1, int(0.25 * fps)), max(1, int(0.35 * fps)), None
    grabbed = start_img = None
    limit = int((sim.max_t + sim.hold + 6) * fps)
    t0 = time.time()
    try:
        while True:
            was_live = sim.live
            sim.frame(dt)
            frames += 1
            cv.begin()
            sim.draw(cv)
            sim.draw_fx(cv)
            cv.glow()
            if job.get("grab") and start_img is None and sim.t >= sim.thumb_start:
                start_img = cv.img.copy()                     # the beginning: left half of the thumbnail
            if job.get("grab") and grabbed is None and ((was_live and not sim.live) or (sim.live and sim.thumb_ready())):
                grabbed = cv.img.copy()                       # the climax, before the banner: thumbnail picture
            cv.hook(sim.hook, sim.accent)
            cv.counter(sim.counter(), sim.accent)
            if sim.banner_txt and sim.done_at is not None:
                cv.banner(sim.banner_txt, sim.accent, sim.t - sim.done_at)
            if job.get("label"):
                cv.corner(job["label"])
            k = min(1.0, frames / fade_in)
            if sim.finished or frames >= limit:
                tail = tail_n if tail is None else tail - 1
                k *= tail / tail_n
            cv.fade(k)
            p.stdin.write(cv.img.tobytes())
            if tail is not None and tail <= 0:
                break
    finally:
        p.stdin.close()
        p.wait()
    if p.returncode:
        raise RuntimeError(f"ffmpeg failed for {key}")
    dur = frames / fps
    track = audio.render(sim.trk, dur, fade_out=0.35)
    audio.write_wav(job["wav"], track)
    if job.get("grab"):
        if grabbed is None:
            grabbed = cv.img.copy()
        cv2.imwrite(job["grab"], cv2.cvtColor(grabbed, cv2.COLOR_RGB2BGR))
        if start_img is not None:
            cv2.imwrite(job["grab"].replace(".png", "_start.png"), cv2.cvtColor(start_img, cv2.COLOR_RGB2BGR))
    info = sim.info()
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
def plan(rng, n, only=None, avoid=()):
    keys = [k for k in (only or SIMS) if k in SIMS]
    w = {k: SIMS[k].weight for k in keys}
    out, used = [], {}
    cap = max(2, math.ceil(n / max(1, len(keys)) * 1.6))
    last = list(avoid)
    for _ in range(n):
        cand = [k for k in keys if k not in last[-2:] and used.get(k, 0) < cap] or keys
        k = rng.choices(cand, weights=[w[c] for c in cand])[0]
        out.append(k)
        used[k] = used.get(k, 0) + 1
        last.append(k)
    return out


def mmss(t):
    t = int(t)
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60:02d}:{t % 60:02d}"


# ------------------------------------------------------------------ thumbnail
def thumbnail(src_png, words, out, seed=0, before=None, start_png=None):
    """split 'before | after' thumbnail: the same simulation at its start and at its climax, a big count on each."""
    if before and start_png and os.path.isfile(start_png):
        W, H = 1280, 720
        canvas = np.zeros((H, W, 3), np.uint8)
        for k, (png, txt, col) in enumerate(((start_png, before, (255, 255, 255)), (src_png, words, (255, 214, 40)))):
            img = cv2.cvtColor(cv2.imread(png), cv2.COLOR_BGR2RGB)
            h, w = img.shape[:2]
            q = min(w, h) / 1080.0
            L = draw.LAYOUTS["16:9"]
            side = int(2 * 400 * L.s * q * 1.04)                       # the arena square
            cx, cy = int(L.cx * q), int(L.cy * q)
            crop = img[max(0, cy - side // 2):cy + side // 2, max(0, cx - side // 2):cx + side // 2]
            pw = W // 2 - 3
            sq = cv2.resize(crop, (H, H), interpolation=cv2.INTER_AREA)
            x0 = (H - pw) // 2
            panel = sq[:, x0:x0 + pw]
            panel = np.clip(panel.astype(np.float32) * 1.15 + 6, 0, 255).astype(np.uint8)   # a little brighter
            canvas[:, k * (W // 2 + 3):k * (W // 2 + 3) + pw] = panel
            size = 96
            while size > 50:
                t = draw.text_image("{" + "#%02x%02x%02x" % col + "}" + txt + "{}", size, pw - 30, stroke=max(6, size // 9))
                if t.shape[1] <= pw - 30 and t.shape[0] <= 150:
                    break
                size -= 6
            draw.blit(canvas, t, k * (W // 2 + 3) + (pw - t.shape[1]) // 2, 22)
        cv2.imwrite(out, cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 94])
        return out
    rng = random.Random(seed)
    W, H = 1280, 720
    img = cv2.cvtColor(cv2.imread(src_png), cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    q = min(w, h) / 1080.0
    L = draw.LAYOUTS["16:9"]
    side = int(860 * L.s * q)
    cy, cx = int(L.cy * q), int(L.cx * q)
    crop = img[max(0, cy - side // 2):cy + side // 2, max(0, cx - side // 2):cx + side // 2]
    bg = cv2.resize(crop, (W, W))[(W - H) // 2:(W - H) // 2 + H]
    bg = (cv2.GaussianBlur(bg, (0, 0), 18) * 0.45).astype(np.uint8)
    sq = cv2.resize(crop, (H - 20, H - 20), interpolation=cv2.INTER_AREA)
    canvas = bg.copy()
    x0 = W - sq.shape[1] - 10
    canvas[10:10 + sq.shape[0], x0:x0 + sq.shape[1]] = np.maximum(canvas[10:10 + sq.shape[0], x0:x0 + sq.shape[1]], sq)
    accent = draw.hsv(rng.random(), 0.75, 1.0)
    parts = words.split()
    if len(parts) >= 2 and len(words) > 9:
        mid = (len(parts) + 1) // 2
        markup = " ".join(parts[:mid]) + "\n*" + " ".join(parts[mid:]) + "*"
    else:
        markup = f"*{words}*"
    size = 150
    while size > 60:
        t = draw.text_image(markup, size, 600, accent, stroke=max(6, size // 10))
        if t.shape[1] <= 600 and t.shape[0] <= 560:
            break
        size -= 10
    draw.blit(canvas, t, 30 + (600 - t.shape[1]) // 2, (H - t.shape[0]) // 2)
    cv2.imwrite(out, cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    return out


# ------------------------------------------------------------------ whole video
def produce(work, minutes=None, seed=None, fps=60, shorts=2, watermark="", procs=None, only=None, log=print,
            res="1080p"):
    """-> {"main", "shorts", "thumb", "meta": {title, description, tags, short_titles, thumbnail_text}, "clips"}"""
    os.makedirs(work, exist_ok=True)
    seed = int(seed if seed is not None else random.SystemRandom().randrange(1, 2 ** 31))
    rng = random.Random(seed)
    minutes = float(minutes or rng.uniform(8.2, 9.8))
    target = minutes * 60
    procs = procs or max(1, min(8, os.cpu_count() or 2))
    L = draw.layout("16:9", res)
    log(f"== sims: seed {seed}, target {minutes:.1f} min, {L.W}x{L.H} {fps} fps, {procs} parallel renders")
    clips, keys = [], []
    # cloud jobs are killed after 6 hours: stop starting clips in time to join, make the Shorts and upload
    t0, cloud = time.time(), bool(os.environ.get("GITHUB_ACTIONS"))
    stop_main, stop_shorts = (t0 + 3.6 * 3600, t0 + 4.4 * 3600) if cloud else (None, None)
    for attempt in range(4):
        have = sum(c["duration"] for c in clips)
        if clips and (have >= target - 20 or (stop_main and time.time() > stop_main)):
            break
        n = max(1, math.ceil((target - have) / 34))
        ks = plan(rng, n, only, avoid=keys)
        jobs = []
        for k in ks:
            i = len(clips) + len(jobs)
            jobs.append({"key": k, "seed": rng.randrange(1, 2 ** 31), "aspect": "16:9", "fps": fps, "res": res,
                         "out": os.path.join(work, f"clip_{i:03d}.mp4"), "wav": os.path.join(work, f"clip_{i:03d}.wav"),
                         "grab": os.path.join(work, f"climax_{i:03d}.png"), "watermark": watermark, "label": ""})
        log(f"  rendering {len(jobs)} clips: {', '.join(ks)}")
        clips += run_jobs(jobs, procs, log, stop_main)
        keys += ks
    if not clips:
        raise RuntimeError("every simulation clip failed to render")
    # trim if far too long (keep whole clips)
    while len(clips) > 3 and sum(c["duration"] for c in clips) - clips[-1]["duration"] >= target + 25:
        clips.pop()

    # the most impressive clip goes first (it names the video and makes the thumbnail)
    fav = [c for c in clips if c["key"] in FAVOURITES]
    fav.sort(key=lambda c: FAVOURITES.index(c["key"]) + rng.random() * 3)
    star = fav[0] if fav else clips[0]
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
        chapters.append(f"{mmss(t)} {c['hook']}")
        t += c["duration"]
    desc = (f"{n} satisfying physics simulations in one video - every bounce plays a note.\n"
            f"Turn the sound on, relax, and guess the final count before it appears!\n\n"
            + "\n".join(chapters) +
            "\n\nAll simulations are made from scratch with code: real 2D physics, generated sound.\n\n"
            "#satisfying #simulation #physics #oddlysatisfying #asmr")
    tags = list(BASE_TAGS)
    for c in clips:
        for tg in KEY_TAGS.get(c["key"], []):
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
        pick = [star] + sorted(clips[1:], key=lambda c: (c["key"] not in FAVOURITES, rng.random()))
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
                         "wav": os.path.join(work, f"short_{i + 1}.wav"), "watermark": watermark, "label": ""})
        for i, r in enumerate(run_jobs(jobs, procs, log)):
            out = os.path.join(work, f"short_{i + 1}.mp4")
            mux(r["out"], r["wav"], out)
            for f in (r["out"], r["wav"]):
                os.remove(f)
            short_paths.append(out)
            short_titles.append(f"{r['hook']} {r['emoji']}"[:90])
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
    log(f"  title: {title}")
    return {"main": main, "shorts": short_paths, "thumb": thumb, "meta": meta, "clips": clips}


def mux(video, wav, out):
    subprocess.run([ffmpeg(), "-y", "-loglevel", "error", "-i", video, "-i", wav, "-map", "0:v", "-map", "1:a",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", out],
                   check=True)


def read_wav(path):
    import wave
    with wave.open(path, "rb") as w:
        data = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32767
    return data.reshape(-1, 2)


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
    a = ap.parse_args()
    if a.list:
        for k, c in SIMS.items():
            print(f"{k:10s} {c.__name__}")
        return
    out = os.path.join(a.out, time.strftime("%Y%m%d-%H%M%S"))
    r = produce(out, a.minutes, a.seed, a.fps, a.shorts, a.watermark, a.procs,
                [k.strip() for k in a.only.split(",") if k.strip()] or None, res=a.res)
    print(json.dumps({k: r[k] for k in ("main", "shorts", "thumb")}, indent=1))
    print(r["meta"]["title"])


if __name__ == "__main__":
    main()
