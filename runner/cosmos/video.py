"""Space & universe videos: facts without a speaker.

    python cosmos/video.py plan --work W --minutes 3 --seed 7 --res 720p [--topic KEY] [--text "words of a link"]
    python cosmos/video.py chunk --work W --chunk 0
    python cosmos/video.py finish --work W
plan writes cosmos_plan.json; the last chunk draws the thumbnail, the one before it the Short."""
import argparse
import json
import math
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.dirname(HERE)
if RUN not in sys.path:
    sys.path.insert(0, RUN)
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from cosmos import data as D, ray as R, scenes as S, sound, topics, words  # noqa: E402

SIZE = {"360p": (640, 360), "720p": (1280, 720), "1080p": (1920, 1080), "1440p": (2560, 1440), "4k": (3840, 2160)}
FPS = S.FPS                                                  # the clock of the scenes; the film itself has OUT pictures per second
OUT = 60


def ff():
    import shutil
    return shutil.which("ffmpeg") or "ffmpeg"


def scene_of(c, P, title=None):
    S.Size.narrow = bool(c.get("narrow"))                    # a Short is narrow: the next thing waits closer, so the picture is never empty
    return S.make(c["kind"], c["keys"], c.get("look") or P["look"], c["ask"] if title is None else title, random.Random(c["seed"]), c.get("metric"), c.get("leg"))


def used(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return []


def remember(path, P):
    q = used(path) + [P["topic"], "look|" + P["look_id"]]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(q, f, indent=0)


def plan(work, minutes, seed, res, memory=(), topic=None, text="", machines=17, log=print):
    os.makedirs(work, exist_ok=True)
    seed = seed or random.randrange(2 ** 31)
    rng = random.Random(seed)
    v = topics.pick(rng, memory, topic, text)
    look = topics.new_look(rng, [m[5:] for m in memory if m.startswith("look|")][-12:])
    P = dict(topic=v["key"], title=v["title"], hook=v["hook"], big=v["big"], heroes=v["heroes"], look=look, look_id=look["id"], seed=seed, res=res, fps=OUT, chapters=topics.chapters(v, minutes, rng), root=rng.choice((98.0, 103.8, 110.0, 116.5, 123.5, 130.8)))
    t, h0 = 0, topics.HUES.index(int(look["id"].split("-")[0]))
    for i, c in enumerate(P["chapters"]):                    # every chapter has its own light, the first one the look of the video
        c["look"] = look if not i else topics.new_look(rng, force=(h0 + (0, 5, 9, 3, 7, 11, 4, 8, 2, 6)[i % 10], rng.choice(("deep", "glass", "soft", "bright"))))
        c["frames"] = scene_of(c, P).frames
        c["start"] = t
        t += c["frames"]
    P["frames"] = t
    n = max(1, min(machines, round(t / 150)))
    if res in ("4k", "1440p"):                               # a large picture with black holes needs about 9 s: small parts, so that none comes near the 6 hours of one machine
        n = max(n, math.ceil(t / 450))
    P["chunks"] = [[t * i // n, t * (i + 1) // n] for i in range(n)]
    c, k = P["chapters"][0], {"sky": 5, "light": 6}.get(P["chapters"][0]["kind"], 8)              # the Short: the same scene with a few stops, about 35 seconds
    ks = scene_of(c, P).keys
    if len(ks) > k:                                          # evenly from the first to the last, but from every part the thing that everybody knows
        n_, w = len(ks), (len(ks) - 1) / (k - 1)
        known = lambda q: 0 if q in ("earth", "sun", "milkyway", "saturn5", "rstarship", "sgra", "iss") else 1 if q in ("moon", "jupiter", "saturn", "betelgeuse", "rshuttle", "andromeda", "ton618") else 2 if q in topics.D.FAME else 3            # noqa: E731
        ks = [ks[0]] + [ks[min(range(max(1, math.ceil((i - .5) * w)), (n_ - 2 if i == k - 2 else math.ceil((i + .5) * w) - 1) + 1), key=lambda j: (known(ks[j]), abs(j - i * w)))] for i in range(1, k - 1)] + [ks[-1]]
    P["short"] = dict(c, narrow=True, keys=list(dict.fromkeys(ks)), look=look, ask="" if c["kind"] == "size" else c["ask"], leg={"sky": 6.0, "light": 4.6, "trip": 4.6}.get(c["kind"], 4.0))
    if c["kind"] == "show":                                  # the true sizes and one action
        L = c["keys"]
        P["short"].update(keys=[L[round(i * (len(L) - 1) / 4)] for i in range(5)] if len(L) > 5 else L, metric=c["metric"].split("+")[0], leg=3.3)
    if c["kind"] in ("close", "deep", "stand"):              # the same place, a little quicker
        L = c["keys"]
        if len([q for q in L if q[0] != ">"]) > 5:
            w_ = [q for q in L if q[0] != ">"]
            L = [q for q in L if q[0] == ">"] + [w_[round(i * (len(w_) - 1) / 4)] for i in range(5)]
        if sum(q[0] == ">" for q in L) == 2:
            L = [q for q in L if q != ">sun"]
        P["short"].update(keys=L, leg={"close": 5.0, "deep": 4.6, "stand": 5.2}[c["kind"]])
        if c["kind"] == "deep":                              # the Short goes into one world
            P["short"]["keys"] = L[:1]
        elif len(L) == 1:                                    # only the landing and the sky
            P["short"]["leg"] = 3.5
    while scene_of(P["short"], P).frames > 50 * FPS and P["short"]["leg"] > 2.5:      # a Short ends by itself, it is never cut off
        P["short"]["leg"] = round(P["short"]["leg"] - .25, 2)
    P["short"]["frames"] = scene_of(P["short"], P).frames
    with open(os.path.join(work, "cosmos_plan.json"), "w", encoding="utf-8") as f:
        json.dump(P, f, indent=1, ensure_ascii=False)
    log(f"== space video: {P['title']}  ({t / FPS / 60:.1f} min, {len(P['chapters'])} chapters, {n} parts)")
    for c in P["chapters"]:
        log(f"   {c['start'] / FPS:6.1f} s  {c['kind']:6s} {c['ask']}  {len(c['keys'])} worlds")
    return P


def load(work):
    with open(os.path.join(work, "cosmos_plan.json"), encoding="utf-8") as f:
        return json.load(f)


def parts(P):
    """drawing jobs: the video parts, the Short, the thumbnail"""
    return len(P["chunks"]) + 2


def maps(keys):
    return R.Maps([D.A[k]["tex"] for k in dict.fromkeys(keys)] + ["sun", "ring"])


def draw(scene, f, M, w, h, more=8):
    f = float(f)
    F = scene.frame(f)
    im = R.develop(R.picture(F, M, w, h, more if h > 720 else 5))
    k = min(1.0, (f + 7) / 15, (scene.frames - f) / 15, scene.dark(f))      # every chapter opens and closes softly
    im = words.draw(im, scene, f, F)
    return (im * k).astype(np.uint8) if k < 1 else im


def pipe(path, w, h, crf):
    return subprocess.Popen([ff(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(OUT), "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-c:v", "libx264", "-preset", "medium",
                             "-crf", str(crf), "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-g", "120", path], stdin=subprocess.PIPE)


def film(path, jobs, w, h, crf=17):
    p = pipe(path, w, h, crf)
    for sc, f, M in jobs:
        p.stdin.write(draw(sc, f, M, w, h).tobytes())
    p.stdin.close()
    if p.wait():
        raise RuntimeError("ffmpeg could not write " + path)


def chunk(work, cid, log=print):
    P = load(work)
    n = len(P["chunks"])
    if cid == n + 1:
        return topics.thumbnail(P, os.path.join(work, "thumbnail.jpg"))
    if cid == n:
        sc = scene_of(P["short"], P)
        sc.tall = True
        M = maps(sc.keys)
        w, h = (1080, 1920) if P["res"] != "360p" else (360, 640)
        film(os.path.join(work, "seg_short.mp4"), ((sc, f, M) for f in np.arange(min(sc.frames, 58 * FPS) * OUT // FPS) * FPS / OUT), w, h, 19)
        return None
    a, b = P["chunks"][cid]

    def jobs():
        for c in P["chapters"]:
            lo, hi = max(a, c["start"]), min(b, c["start"] + c["frames"])
            if lo < hi:
                sc = scene_of(c, P)
                M = maps(sc.keys)
                for f in np.arange(lo * OUT // FPS, hi * OUT // FPS) * FPS / OUT:
                    if f % 100 == 0:
                        log(f"  picture {f} of {a}-{b}")
                    yield sc, f - c["start"], M
    film(os.path.join(work, f"seg_{cid:04d}.mp4"), jobs(), *SIZE[P["res"]])


def loud(wav, silent, out):
    """calm sound: -17 LUFS (the user found -14 too loud here), then joined with the pictures"""
    f = "loudnorm=I=-17:TP=-2:LRA=9"
    e = subprocess.run([ff(), "-hide_banner", "-i", wav, "-af", f + ":print_format=json", "-f", "null", "-"], capture_output=True, text=True, errors="replace").stderr
    j = json.loads(e[e.rindex("{"):e.rindex("}") + 1])
    f += f":measured_I={j['input_i']}:measured_TP={j['input_tp']}:measured_LRA={j['input_lra']}:measured_thresh={j['input_thresh']}:offset={j['target_offset']}:linear=true"
    subprocess.run([ff(), "-y", "-v", "error", "-i", silent, "-i", wav, "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-af", f, "-ar", "48000", "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", "-shortest", out], check=True)


def track(P, chapters, path, seed):
    from scipy.io import wavfile
    N = sum(c["frames"] for c in chapters)
    highs, t, hook, hits, steps = [], 0.0, 0.0, [], []
    for c in chapters:                                       # the big moments: the giant of the start, every wide shot, the last picture
        sc = scene_of(c, P)
        if getattr(sc, "hook", None) and t == 0:                   # the preview at the start has its own music
            hook, hits = sc.H, [e[0] for e in sc.events if e[1] == "hit"]
        if getattr(sc, "wide", None) is not None:
            highs += [t + x for x in ([sc.cut - 1.5] if sc.cut else []) + [a + 4 for a, b in sc.wide] + sc.dive + [sc.frames / FPS - 9]]
        steps += [t + float(x) for x in (sc.t if isinstance(getattr(sc, "t", None), (list, tuple, np.ndarray)) else [])]
        t += c["frames"] / FPS
    y, t = sound.space(N / FPS, P["root"], seed, highs, hook, hits, steps), 0.0
    for c in chapters:
        sc = scene_of(c, P)
        s = sound.scene([e for e in sc.events], c["frames"] / FPS, P["root"])
        k = int(.25 * sound.SR)
        s[-k:] *= np.linspace(1, 0, k)[:, None]
        a = int(round(t * sound.SR))
        s = s[:len(y) - a]
        y[a:a + len(s)] += s
        t += c["frames"] / FPS
    y = sound.room(y)
    n = int(1.2 * sound.SR)
    y[-n:] *= np.linspace(1, 0, n)[:, None] ** 1.5
    y = y / np.abs(y).max() * .8
    wavfile.write(path, sound.SR, (y * 30000).astype(np.int16))


def finish(work, log=print):
    P = load(work)
    segs = [os.path.join(work, f"seg_{i:04d}.mp4") for i in range(len(P["chunks"]))]
    miss = [s for s in segs + [os.path.join(work, "seg_short.mp4"), os.path.join(work, "thumbnail.jpg")] if not os.path.isfile(s)]
    if miss:
        raise RuntimeError(f"{len(miss)} parts are missing, first {miss[0]}")
    lst, silent, wav = (os.path.join(work, n) for n in ("list.txt", "silent.mp4", "a.wav"))
    with open(lst, "w", encoding="utf-8") as f:
        f.writelines(f"file '{os.path.basename(s)}'\n" for s in segs)
    subprocess.run([ff(), "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", silent], check=True)
    track(P, P["chapters"], wav, P["seed"])
    loud(wav, silent, os.path.join(work, "video.mp4"))
    s = dict(P["short"], frames=min(P["short"]["frames"], 58 * FPS))
    track(P, [s], wav, P["seed"] + 1)
    loud(wav, os.path.join(work, "seg_short.mp4"), os.path.join(work, "short1.mp4"))
    for f in (lst, silent, wav):
        os.remove(f)
    meta = topics.seo(P)
    with open(os.path.join(work, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)
    r = check(work)
    log(f"== {meta['title']}  checked: {r}")
    return dict(main=os.path.join(work, "video.mp4"), shorts=[os.path.join(work, "short1.mp4")], meta=meta, thumb=os.path.join(work, "thumbnail.jpg"))


def check(work):
    """every picture of the finished files is decoded once; a broken video is never uploaded"""
    import re
    P, out = load(work), {}
    for name, n, wh in (("video.mp4", P["frames"] * OUT // FPS, SIZE[P["res"]]), ("short1.mp4", min(P["short"]["frames"], 58 * FPS) * OUT // FPS, None)):
        f = os.path.join(work, name)
        q = json.loads(subprocess.run([ff().replace("ffmpeg", "ffprobe") if ff() == "ffmpeg" else os.path.join(os.path.dirname(ff()), "ffprobe"), "-v", "error", "-select_streams", "v", "-show_entries", "stream=width,height,nb_frames,avg_frame_rate", "-of", "json", f], capture_output=True, text=True).stdout)["streams"][0]
        e = subprocess.run([ff(), "-hide_banner", "-i", f, "-vf", "scale=640:-2,blackdetect=d=1.0:pix_th=0.04,freezedetect=n=-62dB:d=3", "-af", "silencedetect=n=-50dB:d=4,ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True, errors="replace")
        t = e.stderr
        lufs = float(re.findall(r"I:\s+(\S+) LUFS", t)[-1])
        bad = [w for w, x in (("errors", re.search(r"corrupt|Invalid|error while", t) or e.returncode), ("black", "black_start" in t), ("frozen", "freeze_start" in t), ("silent", "silence_start" in t), ("loudness", not -18.5 <= lufs <= -15.5),
                              ("pictures", abs(int(q["nb_frames"]) - n) > 2), ("size", wh and (q["width"], q["height"]) != tuple(wh))) if x]
        if bad:
            raise RuntimeError(f"{name} did not pass the check: {bad}  {q}  {lufs} LUFS  " + " ".join(re.findall(r"(?:black_start|freeze_start|silence_start)\S*\s?\S+", t)[:4]))
        out[name] = f"{q['width']}x{q['height']} {q['nb_frames']} pictures {lufs} LUFS"
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=["plan", "chunk", "finish", "all"])
    a.add_argument("--work", default="out3d")
    a.add_argument("--minutes", type=float, default=4)
    a.add_argument("--seed", type=int)
    a.add_argument("--res", default="720p")
    a.add_argument("--topic")
    a.add_argument("--text", default="")
    a.add_argument("--memory", default=os.path.join(RUN, "..", "fleet", "cosmos_used.json"))
    a.add_argument("--chunk", type=int)
    a = a.parse_args()
    if a.mode in ("plan", "all"):
        plan(a.work, a.minutes, a.seed, a.res, used(a.memory), a.topic, a.text)
    if a.mode == "chunk":
        chunk(a.work, a.chunk)
    if a.mode == "all":
        for i in range(parts(load(a.work))):
            chunk(a.work, i)
    if a.mode in ("finish", "all"):
        finish(a.work)
