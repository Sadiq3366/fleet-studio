"""3D video generator (Marble Run / Space & Universe): plan -> render chunks in Blender -> HUD + sound -> final video.

Local (one PC, EEVEE on the GPU when it can):
    python runner/studio3d/make.py local --category marble --minutes 8
Cloud (GitHub Actions matrix, see .github/workflows/render3d.yml):
    make.py plan   --category space --work W ...   -> W/plan.json (+ chunk list for the matrix)
    make.py chunk  --work W --chunk 7              -> W/seg_0007.mp4   (one machine per chunk)
    make.py finish --work W                        -> W/video.mp4, short_*.mp4, thumbnail.jpg, meta.json
"""
import argparse
import glob
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNNER = os.path.dirname(HERE)
for p in (HERE, RUNNER):
    if p not in sys.path:
        sys.path.insert(0, p)

import cv2  # noqa: E402

import cat_marble  # noqa: E402
import cat_space  # noqa: E402
from sims import audio as sims_audio  # noqa: E402
from sims.make import ffmpeg, mmss, mux, read_wav  # noqa: E402

CATS = {"marble": cat_marble, "space": cat_space}
RES = {"720p": (1280, 720), "1080p": (1920, 1080), "1440p": (2560, 1440), "4k": (3840, 2160)}
SEC_PER_FRAME = {"marble": 100.0, "space": 55.0}            # Cycles, 1080p, one 4-core cloud runner (marble measured)


def dims(res, aspect):
    W, H = RES.get(str(res).lower(), RES["1080p"])
    return (H, W) if aspect == "9:16" else (W, H)


def find_blender():
    cands = [os.environ.get("BLENDER", "")]
    d = HERE
    for _ in range(6):                                  # a portable Blender in a "tools" folder above the project
        cands += sorted(glob.glob(os.path.join(d, "tools", "blender-*", "blender.exe")), reverse=True)
        cands += sorted(glob.glob(os.path.join(d, "tools", "blender-*", "blender")), reverse=True)
        d = os.path.dirname(d)
    cands += ["/opt/blender/blender", shutil.which("blender") or ""]
    for c in cands:
        if c and os.path.isfile(c):
            return c
    raise RuntimeError("Blender not found: install Blender 4.2+ or set BLENDER=path/to/blender")


def default_engine():
    e = os.environ.get("STUDIO3D_ENGINE")
    if e:
        return e.upper()
    return "CYCLES" if os.environ.get("GITHUB_ACTIONS") else "EEVEE"


# ---------------------------------------------------------------- plan
def plan(category, work, minutes=None, seed=None, fps=30, res="1080p", aspect="16:9", opts=None, shorts=1,
         engine=None, samples=None, chunk_frames=None, music=True, log=print):
    cat = CATS[category]
    os.makedirs(work, exist_ok=True)
    opts = dict(opts or {})
    seed = int(seed if seed is not None else random.SystemRandom().randrange(1, 2 ** 31))
    rng = random.Random(seed)
    minutes = float(minutes or rng.uniform(8.0, 9.5))
    target = minutes * 60
    W, H = dims(res, aspect)
    engine = (engine or default_engine()).upper()
    if samples is None:                                 # Cycles: few samples + AI denoiser; EEVEE: anti-aliasing passes
        samples = 20 if engine == "CYCLES" else 64
    log(f"== {category}: seed {seed}, {minutes:.1f} min, {W}x{H} {fps} fps, {engine}")
    clips, total = [], 0.0
    themes = cat.theme_cycle(rng, opts)
    while not clips or (total < target - 12 and len(clips) < 60):
        nx = next(themes, None)
        if nx is None:
            log(f"  every different scene was used once: the video stays at {total / 60:.1f} min instead of repeating")
            break
        o = dict(opts, **nx)
        c = cat.plan_clip(rng.randrange(1, 2 ** 31), dict(o, _winners=[x.get("winner") for x in clips]), fps, work, len(clips))
        c.update(kind="main", aspect=aspect, res=[W, H], idx=len(clips), opts=o, number=len(clips) + 1)
        clips.append(c)
        total += c["frames"] / fps
        log(f"  clip {len(clips)}: {c['label']}  {c['frames'] / fps:.0f}s")
    for s in range(int(shorts or 0)):
        nx = next(themes, None) or next(cat.theme_cycle(rng, opts))      # the Short is a video of its own
        o = dict(opts, **nx, seconds=float(rng.uniform(28, 36)), short=True)
        c = cat.plan_clip(rng.randrange(1, 2 ** 31), o, fps, work, len(clips))
        if c["frames"] / fps > 59:
            log(f"  short {s + 1}: too long ({c['frames'] / fps:.0f}s) - skipped")
            continue
        sW, sH = dims(res, "9:16")
        c.update(kind="short", aspect="9:16", res=[sW, sH], idx=len(clips), opts=o, number=None)
        clips.append(c)
        log(f"  short {s + 1}: {c['label']}  {c['frames'] / fps:.0f}s")
    # chunks (one machine each in the cloud)
    if not chunk_frames:
        px = W * H / (1920 * 1080)
        chunk_frames = int(max(30, min(600, 9000 / (SEC_PER_FRAME[category] * px))))
    total_frames = sum(c["frames"] for c in clips)
    chunk_frames = max(chunk_frames, math.ceil(total_frames / 250))          # GitHub matrix limit: 256 jobs
    chunks = []
    for c in clips:
        for f0 in range(0, c["frames"], chunk_frames):
            chunks.append({"id": len(chunks), "clip": c["idx"], "f0": f0, "f1": min(c["frames"], f0 + chunk_frames)})
    P = {"category": category, "seed": seed, "fps": fps, "engine": engine, "samples": samples, "music": music,
         "clips": clips, "chunks": chunks, "minutes": minutes, "created": time.time()}
    # the clip that will name the video (same random state as finish()): its chunks also render a 4K thumbnail picture
    P["star"] = cat.title([c for c in clips if c["kind"] == "main"], random.Random(seed + 1))[1]["idx"]
    with open(os.path.join(work, "plan.json"), "w", encoding="utf-8") as f:
        json.dump(P, f, indent=1)
    frames = sum(c["frames"] for c in clips)
    log(f"  {len(clips)} clips, {frames} frames, {len(chunks)} chunks of <= {chunk_frames} frames")
    return P


def estimate_hours(P, machines=20):
    """rough wall-clock time on GitHub's free 4-core machines (Cycles)."""
    sec = 0.0
    for c in P["clips"]:
        W, H = c["res"]
        sec += c["frames"] * SEC_PER_FRAME[P["category"]] * (W * H) / (1920 * 1080)
    per_chunk = sec / max(1, len(P["chunks"]))
    waves = math.ceil(len(P["chunks"]) / machines)
    return (waves * per_chunk + 600) / 3600


def load_plan(work):
    with open(os.path.join(work, "plan.json"), encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------- render one chunk
def run_blender(job, work, log):
    jp = os.path.join(work, f"job_{job['tag']}.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(job, f)
    cmd = [find_blender(), "-b", "--factory-startup", "--python-exit-code", "1",
           "-P", os.path.join(HERE, "bl", "run.py"), "--", jp]
    t0 = time.time()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                         errors="replace")
    tail, done = [], 0
    for line in p.stdout:
        line = line.rstrip()
        tail = (tail + [line])[-40:]
        if line.startswith("[studio3d] frame"):
            done += 1
            if done == 1 or done % 25 == 0:
                log(f"    frame {line.split()[2]} ({done} done, {(time.time() - t0) / done:.1f}s/frame)")
        elif line.startswith("[studio3d]"):
            log("    " + line[11:])
    if p.wait() != 0:
        raise RuntimeError("Blender failed:\n" + "\n".join(tail[-25:]))


def encoder(out, W, H, fps, crf=14):
    # constant quality, with a ceiling: star fields would otherwise reach 50 Mbps (3 GB for 8 minutes)
    top = int(20000 * (W * H / (1920 * 1080)) ** 0.75 * (1.4 if fps > 30 else 1.0))
    cmd = [ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
           "-maxrate", f"{top}k", "-bufsize", f"{top * 2}k",
           "-pix_fmt", "yuv420p", "-g", str(fps * 2), "-movflags", "+faststart", out]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def _frame_ok(path):
    return os.path.isfile(path) and cv2.imread(path, cv2.IMREAD_COLOR) is not None


def render_chunk(P, cid, work, log=print, keep_frames=False):
    ch = P["chunks"][cid]
    clip = P["clips"][ch["clip"]]
    cat = CATS[P["category"]]
    out = os.path.join(work, f"seg_{cid:04d}.mp4")
    if os.path.isfile(out) and os.path.getsize(out) > 0:
        return out
    W, H = clip["res"]
    frames_dir = os.path.join(work, f"frames_{cid:04d}")
    job = dict(cat.blender_job(clip, work), seed=clip["seed"], fps=P["fps"], res=[W, H], engine=P["engine"],
               opts=clip.get("opts", {}), out=frames_dir, f0=ch["f0"], f1=ch["f1"], tag=f"{cid:04d}",
               aspect=clip["aspect"])
    if P.get("samples"):
        job["samples"] = int(P["samples"])
    log(f"  chunk {cid}: clip {clip['idx']} frames {ch['f0']}-{ch['f1'] - 1} ({W}x{H}, {P['engine']})")
    # only the frames that are missing or unreadable are rendered: one damaged file doesn't cost the whole chunk,
    # and an interrupted render carries on where it stopped
    for attempt in range(3):
        todo = [f for f in range(ch["f0"], ch["f1"])
                if not _frame_ok(os.path.join(frames_dir, f"f_{f:05d}.png"))]
        if not todo and os.path.isfile(os.path.join(frames_dir, "info.json")):
            break
        for f in todo:                                   # Blender skips files that exist, even damaged ones
            bad = os.path.join(frames_dir, f"f_{f:05d}.png")
            if os.path.isfile(bad):
                os.remove(bad)
        if len(todo) < ch["f1"] - ch["f0"]:
            log(f"    {len(todo)} frames left to render")
            job["frame_list"] = todo
        run_blender(job, work, log)
    hud = cat.hud(clip, work, W, H, clip.get("number"))
    if hasattr(hud, "set_scene"):
        with open(os.path.join(frames_dir, "info.json"), encoding="utf-8") as fh:
            hud.set_scene(json.load(fh))
    if hasattr(hud, "seek"):
        hud.seek(ch["f0"])
    enc = encoder(out + ".part.mp4", W, H, P["fps"])
    best, best_img, best_f = -1.0, None, None
    for f in range(ch["f0"], ch["f1"]):
        img = cv2.imread(os.path.join(frames_dir, f"f_{f:05d}.png"), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"frame {f} of chunk {cid} is missing")
        if f % 6 == 0 and f >= 0.05 * clip["frames"]:      # thumbnail candidates: clean frames (no HUD)
            sc = frame_score(img) + (hud.thumb_bonus(f) if hasattr(hud, "thumb_bonus") else 0.0)
            if sc > best:
                best, best_img, best_f = sc, (hud.thumb_crop(img, f) if hasattr(hud, "thumb_crop") else img).copy(), f
        img = cv2.cvtColor(grade(img), cv2.COLOR_BGR2RGB)
        hud.draw(img, f)
        enc.stdin.write(img.tobytes())
    enc.stdin.close()
    if enc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed for chunk {cid}")
    if best_img is not None and P.get("star") == clip["idx"]:
        big = thumb_still(job, best_f, P, work, log)
        if big is not None:
            best_img = hud.thumb_crop(big, best_f) if hasattr(hud, "thumb_crop") else big
    if best_img is not None:
        cv2.imwrite(os.path.join(work, f"climax_{clip['idx']:03d}_{cid:04d}_{int(best * 10):06d}.png"), best_img)
    os.replace(out + ".part.mp4", out)
    if not keep_frames:
        shutil.rmtree(frames_dir, ignore_errors=True)
    return out


def thumb_still(job, f, P, work, log):
    """render one frame again, much larger and cleaner, without motion blur: the source of a sharp thumbnail."""
    cyc = P["engine"] == "CYCLES"
    W, H = (3840, 2160) if cyc else (2560, 1440)
    if job["aspect"] == "9:16":
        W, H = H, W
    out = job["out"] + "_thumb"
    j = dict(job, res=[W, H], out=out, frame_list=[f], tag=job["tag"] + "t", motion_blur=False,
             samples=48 if cyc else 64)
    try:
        run_blender(j, work, log)
        return cv2.imread(os.path.join(out, f"f_{f:05d}.png"), cv2.IMREAD_COLOR)
    except Exception as e:                                   # noqa: BLE001 - the normal frame is good enough then
        log(f"    large thumbnail picture failed ({str(e)[-200:]}) - using the video frame")
        return None
    finally:
        shutil.rmtree(out, ignore_errors=True)


def grade(img):
    """final polish on every rendered frame: crisper detail (unsharp mask) and a little more colour."""
    q = max(1.0, min(img.shape[:2]) / 1080.0)
    soft = cv2.GaussianBlur(img, (0, 0), 1.1 * q)
    img = cv2.addWeighted(img, 1.45, soft, -0.45, 0)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * 1.12, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def frame_score(img):
    """how good a frame is as a thumbnail: well lit, colourful, not blown out (marbles / nebula colours)."""
    s = cv2.resize(img, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
    b, g, r = s[..., 0], s[..., 1], s[..., 2]
    rg, yb = r - g, 0.5 * (r + g) - b
    colour = np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
    lum = (0.3 * r + 0.59 * g + 0.11 * b)
    return max(0.0, colour + 0.35 * min(lum.mean(), 130.0) + 0.15 * lum.std() - 1.5 * max(0.0, lum.mean() - 185.0))


# ---------------------------------------------------------------- finish
def _concat(files, out):
    lst = out + ".txt"
    with open(lst, "w", encoding="utf-8") as f:
        for p in files:
            f.write(f"file '{os.path.abspath(p).replace(os.sep, '/')}'\n")
    subprocess.run([ffmpeg(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", out],
                   check=True)
    os.remove(lst)


def _fit(a, n):
    return a[:n] if len(a) >= n else np.vstack([a, np.zeros((n - len(a), 2), np.float32)])


def grab(video, t, out):
    subprocess.run([ffmpeg(), "-y", "-loglevel", "error", "-ss", f"{max(0.0, t):.2f}", "-i", video, "-frames:v", "1",
                    out], check=True)
    return out


def thumbnail3d(src_png, words, out, accent=(255, 214, 40)):
    """full-bleed 3D frame, darkened top, huge outlined text."""
    from sims.draw import blit, text_image
    img = cv2.cvtColor(grade(cv2.imread(src_png)), cv2.COLOR_BGR2RGB)      # same colours as the video
    img = cv2.resize(img, (1920, 1080), interpolation=cv2.INTER_AREA if img.shape[1] > 1920 else cv2.INTER_LANCZOS4)
    grad = np.clip(1.0 - np.linspace(0, 2.2, 1080), 0.0, 1.0)[:, None, None]
    img = (img * (1 - 0.55 * grad)).astype(np.uint8)
    img = np.clip((img.astype(np.float32) - 128) * 1.12 + 132, 0, 255).astype(np.uint8)      # punchier
    t = text_image(words, 200, 1250, accent, stroke=16)
    blit(img, t, 50, 24)
    q = 95
    while True:                                              # YouTube takes thumbnails up to 2 MB
        cv2.imwrite(out, cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
        if os.path.getsize(out) < 1_900_000 or q <= 70:
            return out
        q -= 5


def finish(P, work, log=print, keep=False):
    cat = CATS[P["category"]]
    fps = P["fps"]
    rng = random.Random(P["seed"] + 1)
    per_clip = {}
    for ch in P["chunks"]:
        per_clip.setdefault(ch["clip"], []).append(os.path.join(work, f"seg_{ch['id']:04d}.mp4"))
    missing = [p for ps in per_clip.values() for p in ps if not os.path.isfile(p)]
    if missing:
        raise RuntimeError(f"{len(missing)} rendered segments are missing, e.g. {os.path.basename(missing[0])}")
    log("== sound + joining")
    mains = [c for c in P["clips"] if c["kind"] == "main"]
    shorts = [c for c in P["clips"] if c["kind"] == "short"]
    vids, auds = [], []
    for c in mains:
        v = os.path.join(work, f"clip_{c['idx']:03d}.mp4")
        _concat(per_clip[c["idx"]], v)
        vids.append(v)
        auds.append(_fit(cat.audio(c, work, P.get("music", True)), int(round(c["frames"] * sims_audio.SR / fps))))
    silent = os.path.join(work, "video_silent.mp4")
    _concat(vids, silent)
    wav = os.path.join(work, "video.wav")
    sims_audio.write_wav(wav, np.vstack(auds))
    main = os.path.join(work, "video.mp4")
    mux(silent, wav, main)
    total = sum(c["frames"] for c in mains) / fps
    log(f"  video: {len(mains)} clips, {total / 60:.1f} min")
    title, star = cat.title(mains, rng)
    chapters, t = [], 0.0
    for c in mains:
        chapters.append(f"{mmss(t)} {c['chapter']}")
        t += c["frames"] / fps
    desc = cat.description(mains, chapters)
    t_star = sum(c["frames"] for c in mains[:mains.index(star)]) / fps + star["climax_frame"] / fps
    cands = sorted(glob.glob(os.path.join(work, f"climax_{star['idx']:03d}_*.png")),
                   key=lambda p: int(os.path.splitext(p)[0].rsplit("_", 1)[1]))
    png = cands[-1] if cands else ""
    if not png:
        png = grab(main, t_star, os.path.join(work, "climax.png"))
    words = cat.thumb_words(star)
    thumb = thumbnail3d(png, words, os.path.join(work, "thumbnail.jpg"))
    short_paths, short_titles = [], []
    for i, c in enumerate(shorts):
        v = os.path.join(work, f"short_{i + 1}_silent.mp4")
        _concat(per_clip[c["idx"]], v)
        w = os.path.join(work, f"short_{i + 1}.wav")
        sims_audio.write_wav(w, _fit(cat.audio(c, work, P.get("music", True)), int(round(c["frames"] * sims_audio.SR / fps))))
        out = os.path.join(work, f"short_{i + 1}.mp4")
        mux(v, w, out)
        for f in (v, w):
            os.remove(f)
        short_paths.append(out)
        short_titles.append(cat.short_title(c, rng)[:90])
    meta = {"title": title[:100], "description": desc, "tags": cat.TAGS[:30], "short_titles": short_titles,
            "thumbnail_text": words, "seed": P["seed"], "chapters": chapters, "category": P["category"]}
    with open(os.path.join(work, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "clips": P["clips"]}, f, indent=1, ensure_ascii=False)
    if not keep:
        for p in vids + [silent, wav, png] + [p for ps in per_clip.values() for p in ps]:
            try:
                os.remove(p)
            except OSError:
                pass
    log(f"  title: {meta['title']}")
    return {"main": main, "shorts": short_paths, "thumb": thumb, "meta": meta, "clips": P["clips"]}


# ---------------------------------------------------------------- local, all in one
def produce(category, work, minutes=None, seed=None, fps=30, res="1080p", aspect="16:9", opts=None, shorts=1,
            engine=None, samples=None, music=True, log=print):
    P = plan(category, work, minutes, seed, fps, res, aspect, opts, shorts, engine, samples, None, music, log)
    t0 = time.time()
    for ch in P["chunks"]:
        render_chunk(P, ch["id"], work, log)
        done = ch["id"] + 1
        left = (time.time() - t0) / done * (len(P["chunks"]) - done)
        log(f"  {done}/{len(P['chunks'])} chunks rendered, about {left / 60:.0f} min left")
    return finish(P, work, log)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["local", "plan", "chunk", "finish", "matrix"])
    ap.add_argument("--category", default="marble", choices=list(CATS))
    ap.add_argument("--work", default=os.path.join(os.getcwd(), "out3d"))
    ap.add_argument("--minutes", type=float)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--res", default="1080p")
    ap.add_argument("--aspect", default="16:9")
    ap.add_argument("--shorts", type=int, default=1)
    ap.add_argument("--engine")
    ap.add_argument("--samples", type=int)
    ap.add_argument("--chunk", type=int)
    ap.add_argument("--chunk-frames", type=int)
    ap.add_argument("--opts", default="{}", help='JSON, e.g. {"theme": "neon", "count": 12, "speed": 1.2}')
    ap.add_argument("--no-music", action="store_true")
    a = ap.parse_args()
    opts = json.loads(a.opts or "{}")
    if a.mode == "local":
        work = os.path.join(a.work, time.strftime("%Y%m%d-%H%M%S"))
        r = produce(a.category, work, a.minutes, a.seed, a.fps, a.res, a.aspect, opts, a.shorts, a.engine, a.samples,
                    not a.no_music)
        print(json.dumps({k: r[k] for k in ("main", "shorts", "thumb")}, indent=1))
        print("title:", r["meta"]["title"])
    elif a.mode == "plan":
        P = plan(a.category, a.work, a.minutes, a.seed, a.fps, a.res, a.aspect, opts, a.shorts, a.engine, a.samples,
                 a.chunk_frames, not a.no_music)
        gh = os.environ.get("GITHUB_OUTPUT")
        if gh:
            with open(gh, "a", encoding="utf-8") as f:
                f.write("chunks=" + json.dumps([c["id"] for c in P["chunks"]]) + "\n")
    elif a.mode == "chunk":
        render_chunk(load_plan(a.work), a.chunk, a.work)
    elif a.mode == "finish":
        r = finish(load_plan(a.work), a.work)
        print("title:", r["meta"]["title"])


if __name__ == "__main__":
    main()
