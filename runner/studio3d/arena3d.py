"""CHALLENGE VIDEOS IN 3D: the levels of sims/show.py (guess what 1 ball builds, what is behind the wall, who survives, who takes the land)
as real arenas in the studio, with the quiz panel on the left. 3-5 minutes.

    python arena3d.py plan --work W --minutes 4 [--kind build --theme flags | --text "title of a reference"]
    python arena3d.py chunk --work W --chunk N        (N = number of parts: the thumbnail)
    python arena3d.py finish --work W
Everything random and every simulation happens in plan: the drawing machines only draw the saved record."""
import argparse
import importlib.util
import json
import os
import random
import re
import subprocess
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SIMS = os.path.join(os.path.dirname(HERE), "sims")
if SIMS not in sys.path:
    sys.path.insert(0, SIMS)

import board as B  # noqa: E402
import notes  # noqa: E402
import pro_make as PM  # noqa: E402
import quiz  # noqa: E402
import show  # noqa: E402
import solid  # noqa: E402

_s = importlib.util.spec_from_file_location("studio3d_make", os.path.join(HERE, "make.py"))       # sims has a make.py too
M3 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(M3)

FPS, PANEL, HOOK = 30, 600, 2.6                              # Full HD: 30 pictures a second, 4K: 60 (see rate)
STUDIOS = ["beige", "ocean", "lilac", "mint", "rose", "sage", "apricot", "dusk", "blush"]


def rate(P):
    global FPS
    FPS = P["fps"]
    return P


def panel_video(path, w, h):
    """every picture is a key picture: any part can start anywhere"""
    return subprocess.Popen([PM.FF, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast",
                             "-crf", "12", "-pix_fmt", "yuv444p", "-g", "30", "-threads", "2", path], stdin=subprocess.PIPE)


def bake(a):
    """one level: record for Blender, panel pictures, sound"""
    j, work, K, tall, fps = a
    rate(dict(fps=fps))
    step = 60 // fps
    cv2.setNumThreads(1)
    s = show.scene(j)
    if (s.code, s.length) != (j["code"], j["length"]):       # end screen, title and final are made from the plan
        raise RuntimeError(f"{j['name']} ({j['machine']}) is not the planned game: {s.code} {s.length}, planned {j['code']} {j['length']}")
    stem = os.path.join(work, j["name"])
    n = solid.export(s, stem, step)
    for t in (False, True) if tall else (False,):
        b = B.Board(K, t)
        w = b.W if t else PANEL * K
        p = panel_video(stem + ("_panel_tall.mp4" if t else "_panel.mp4"), w, b.H)
        for i in range(n):
            b.full[:] = 0
            b.panel(s.hud(i * step))
            p.stdin.write(np.ascontiguousarray(b.full[:, :w]).data)
        show.close(p)
    N = notes.Notes(np.random.default_rng(j["seed"]))
    s.notes(N)
    y, _ = N.render(n / FPS)
    np.savez_compressed(stem + "_sound.npz", y=(np.clip(y / (np.abs(y).max() + 1e-9), -1, 1) * 32000).astype(np.int16), top=float(np.abs(y).max()))
    return dict(frames=n, shown=int(s.shown // step), stages=solid.stages(s, step, np.random.default_rng(j["seed"])), reach=float(s.bound))


def plan(work, minutes=4.0, seed=None, res="1080p", used=(), text="", kind=None, theme=None, parts=36, log=print):
    os.makedirs(work, exist_ok=True)
    seed = int(seed or random.SystemRandom().randrange(1, 2 ** 31))
    rng = random.Random(seed + 77)
    K = 2 if res == "4k" else 1
    fps = rate(dict(fps=60 if K > 1 else 30))["fps"]
    parts = 240 if K > 1 else parts                          # small parts: some free machines are 4x slower than others
    procs = max(1, min(6, (os.cpu_count() or 2)))
    show.INTRO = HOOK
    P = show.plan(minutes, seed, list(used), procs, log, text, kind, theme)
    L = P["levels"]
    order = STUDIOS[:]
    rng.shuffle(order)
    vert = min(range(len(L)), key=lambda i: (L[i]["shape"] in ("wide", "capsule", "diamond"), L[i]["format"] == "war", rng.random()))
    with PM.pool(procs if K == 1 else max(1, procs // 2)) as ex:
        facts = list(ex.map(bake, [(j, work, K, i == vert, fps) for i, j in enumerate(L)]))
    for i, (j, f) in enumerate(zip(L, facts)):
        j.update(f, studio=order[i % len(order)], orbit=round(rng.random(), 2))
    big = [len(L) - 1, len(L) // 2] if len(L) > 2 else [len(L) - 1]
    pieces, half = [], int(HOOK * FPS) // len(big)
    for i in big:                                            # the start: the biggest moments, fast, the answer stays hidden
        s = L[i]["shown"]
        end = .60 if L[i]["format"] in show.QUIZ else .8
        pieces.append(dict(level=i, frames=[int(s * (.28 + (end - .28) * q / half)) for q in range(half)], over="hook"))
    pieces += [dict(level=i, frames=list(range(j["frames"])), over="panel") for i, j in enumerate(L)]
    main = len(pieces)
    pieces.append(dict(level=vert, frames=list(range(L[vert]["frames"])), over="tall"))
    todo = [(n, k) for n, p in enumerate(pieces) for k in range(len(p["frames"]))]
    size = -(-len(todo) // min(parts, max(1, len(todo) // 40)))
    chunks = []
    for a in range(0, len(todo), size):                      # a part never mixes wide and tall pictures
        c = {}
        for n, k in todo[a:a + size]:
            c.setdefault(n, []).append(k)
        wide = {n: (v[0], v[-1] + 1) for n, v in c.items() if n < main}
        tall = {n: (v[0], v[-1] + 1) for n, v in c.items() if n >= main}
        chunks += [[[n, *v] for n, v in q.items()] for q in (wide, tall) if q]
    noun = quiz.THEMES[P["theme"]][0]
    hook = rng.choice(show.HOOKS[P["kind"]]).format(n=show.core(P), noun=noun).replace("SS*", "S*")
    P.update(res=res, K=K, fps=fps, pieces=pieces, main=main, chunks=chunks, vert=vert, hook=hook, star=next(i for i, j in enumerate(L) if j is show.star(P)[0]))
    name = show.title(P, {u[6:] for u in used if u.startswith("title|")}, random.Random(seed))
    P["title"] = f"{name} | 3D" if len(name) <= 95 else name
    PM.write_json(os.path.join(work, "arena_plan.json"), P)
    log(f"== 3D challenge '{P['kind']}' with {P['theme']}: {len(L)} levels, {sum(len(p['frames']) for p in pieces[:main]) / FPS / 60 + show.OUTRO / 60:.1f} min, {len(todo)} pictures in {len(chunks)} parts")
    return P


def load(work):
    return rate(PM.read_json(os.path.join(work, "arena_plan.json"), None))


def blender(job, path):
    PM.write_json(path, job)
    for n in range(2):
        p = subprocess.run([M3.find_blender(), "-b", "--factory-startup", "--python-exit-code", "1", "-P", os.path.join(HERE, "bl", "run.py"), "--", path], capture_output=True, text=True, errors="replace")
        if not p.returncode:
            return
    raise RuntimeError((p.stdout + p.stderr)[-1500:])


def job_of(P, work, j, size, out, frames, **k):
    stem = os.path.join(os.path.abspath(work), j["name"])
    cyc = os.environ.get("STUDIO3D_ENGINE", "EEVEE") == "CYCLES"
    return dict(dict(category="arena", scene=stem + ".json", sim=stem + ".npz", seed=1, fps=FPS, res=list(size), engine="CYCLES" if cyc else "EEVEE", samples=(3 if P["K"] > 1 else 5) if cyc else 10, motion_blur=False,
                     look="AgX - High Contrast", studio=j["studio"], orbit=j["orbit"], out=os.path.abspath(out), frame_list=sorted(set(frames))), **k)


def lively(im):
    """a bit more colour after the film look"""
    h = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    h[..., 1] = cv2.convertScaleAbs(h[..., 1], alpha=1.16)
    return cv2.cvtColor(h, cv2.COLOR_HSV2RGB)


def hook_text(P, K, i):
    size = 100
    t = B.words(P["hook"], size * K, width=530 * K, accent=B.YELLOW)
    while t.shape[0] > 700 * K:
        size -= 8
        t = B.words(P["hook"], size * K, width=530 * K, accent=B.YELLOW)
    return B.zoom(t, 1 + .10 * max(0, 1 - i / (.24 * FPS)))


def lay(im, card, K, tall, k=1.0):
    """the quiz panel over the studio: a dark column with a light edge, or (9:16) dark top and bottom"""
    if tall:
        m = card.max(2, keepdims=True).astype(np.float32) / 255
        H = im.shape[0]
        y = np.arange(H) / H
        dark = 1 - .88 * np.clip(np.maximum((.215 - y) / .05, (y - .705) / .05), 0, 1)
        im = im * dark[:, None, None]
        a = np.clip(m * 3, 0, 1)
        out = im * (1 - a) + card * a
    else:
        out = im.astype(np.float32)
        w = PANEL * K
        out[:, :w] = np.maximum(card, (13, 14, 20))
        out[:, w:w + 5 * K] = (255, 214, 10)
    return np.clip(out * k, 0, 255).astype(np.uint8)


def chunk(work, cid, log=print):
    P = load(work)
    K, L = P["K"], P["levels"]
    if cid == len(P["chunks"]):
        return thumb(P, work, log)
    first = P["pieces"][P["chunks"][cid][0][0]]
    tall = first["over"] == "tall"
    W, H = (1080 * K, 1920 * K) if tall else (1920 * K, 1080 * K)
    tmp = os.path.join(work, f"part_{cid:04d}.mp4")
    enc = M3.encoder(tmp, W, H, FPS, 15)
    for n, a, b in P["chunks"][cid]:
        p = P["pieces"][n]
        j, t = L[p["level"]], time.time()
        fd = os.path.join(work, f"f{cid}_{n}")
        blender(job_of(P, work, j, (W, H), fd, p["frames"][a:b], tall=tall), os.path.join(work, f"job{cid}_{n}.json"))
        log(f"  {j['name']} {p['over']} pictures {a}-{b}: {(time.time() - t) / (b - a):.1f} s each")
        cap = None
        if p["over"] != "hook":
            cap = cv2.VideoCapture(os.path.join(work, j["name"] + ("_panel_tall.mp4" if tall else "_panel.mp4")))
            for _ in range(a):
                cap.grab()
        N = len(p["frames"])
        for i in range(a, b):
            im = cv2.imread(os.path.join(fd, f"f_{p['frames'][i]:05d}.png"))
            if im is None:
                raise RuntimeError(f"picture {p['frames'][i]} of {j['name']} is missing")
            im = lively(im)
            if cap:
                ok, card = cap.read()
                if not ok:
                    raise RuntimeError(f"panel picture {i} of {j['name']} is missing")
                card = cv2.cvtColor(card, cv2.COLOR_BGR2RGB)
                k = min(1, (i + 1) / (.13 * FPS), (N - i) / (.16 * FPS))
            else:
                card = np.zeros((H, PANEL * K, 3), np.uint8)
                q = hook_text(P, K, i + (0 if n == 0 else 999))
                B.put(card, q, 40 * K, 540 * K - q.shape[0] / 2)
                k = 1
            enc.stdin.write(lay(im, card, K, tall, k).tobytes())
        for f in os.listdir(fd):
            os.remove(os.path.join(fd, f))
    enc.stdin.close()
    if enc.wait():
        raise RuntimeError("video part failed")
    os.replace(tmp, os.path.join(work, f"seg_{cid:04d}.mp4"))


def thumb(P, work, log=print):
    """three pictures of one level next to each other: 0% | 46% | 99%, and the sign "4K 60 FPS" when it is true"""
    j = P["levels"][P["star"]]
    fd = os.path.join(work, "f_thumb")
    blender(job_of(P, work, j, (854, 1440), fd, [f for f, _ in j["stages"]], samples=40, panel=True, whole=True, prefilter="ACCURATE", quality="HIGH", orbit=.12), os.path.join(work, "job_thumb.json"))
    im = np.zeros((720, 1280, 3), np.uint8)
    for k, (f, t) in enumerate(j["stages"]):
        q = lively(cv2.imread(os.path.join(fd, f"f_{f:05d}.png")))
        q = cv2.addWeighted(q, 1.4, cv2.GaussianBlur(q, (0, 0), 2), -.4, 0)
        x = k * 427
        im[:, x:x + 427] = cv2.resize(q, (427, 720), interpolation=cv2.INTER_AREA)[:, :1280 - x]
        B.middle(im, B.fit(t, 122, 390, stroke=8), k * 427 + 213, 84)
    for x in (427, 854):
        im[:, x - 3:x + 3] = 255
    if P["K"] > 1:
        B.badge(im, "4K", P["fps"])
    cv2.imwrite(os.path.join(work, "thumbnail.jpg"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 94])


def sound_of(work, j, n=None):
    d = np.load(os.path.join(work, j["name"] + "_sound.npz"))
    return d["y"].astype(np.float32) / 32000 * float(d["top"])


def finish(work, log=print):
    P = load(work)
    L, K = P["levels"], P["K"]
    seg = lambda i: os.path.join(work, f"seg_{i:04d}.mp4")                                                         # noqa: E731
    miss = [i for i in range(len(P["chunks"])) if not os.path.isfile(seg(i))]
    if miss:
        raise RuntimeError(f"{len(miss)} parts are missing, first {miss[0]}")
    wide = [i for i, c in enumerate(P["chunks"]) if c[0][0] < P["main"]]
    show.FPS, show.pipe = FPS, lambda path, w, h, threads=2, K=1: M3.encoder(path, w, h, FPS, 15)
    show.outro(dict(plan=P, out=work, K=K))
    silent = os.path.join(work, "silent.mp4")
    M3._concat([seg(i) for i in wide] + [os.path.join(work, "outro_silent.mp4")], silent)
    N, y, t = notes.Notes(np.random.default_rng(P["seed"])), [], 0.0
    n = sum(len(p["frames"]) for p in P["pieces"] if p["over"] == "hook")
    for q in range(0, n, FPS // 10):
        N.hit(q / FPS, 0, .5 + .5 * q / n, q / n, q % (FPS // 10 * 4) == 0)
    y.append(N.render(n / FPS)[0])
    t, ch, rows = n / FPS, [], [n / FPS]
    for i, j in enumerate(L):
        ch.append(f"{M3.mmss(0 if i == 0 else t)} {j['chapter']}")
        t += j["frames"] / FPS
        y.append(sound_of(work, j)[:round(j["frames"] / FPS * notes.SR)])
    y.append(np.load(os.path.join(work, "outro_notes.npy")))
    wav, video = os.path.join(work, "a.wav"), os.path.join(work, "video.mp4")
    notes.master(PM.FF, np.vstack(y), wav)
    mux = lambda v, w, o: subprocess.run([PM.FF, "-y", "-loglevel", "error", "-i", v, "-i", w, "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-shortest",      # noqa: E731
                                          "-movflags", "+faststart", o], check=True)
    mux(silent, wav, video)
    t += show.OUTRO
    want = sum(len(p["frames"]) for p in P["pieces"][:P["main"]]) + int(show.OUTRO * FPS)
    check(video, want, log)
    v = L[P["vert"]]
    st, short = os.path.join(work, "short_silent.mp4"), os.path.join(work, "short_1.mp4")
    M3._concat([seg(i) for i in range(len(P["chunks"])) if i not in wide], st)
    notes.master(PM.FF, sound_of(work, v), wav)
    mux(st, wav, short)
    S, T, _ = quiz.THEMES[P["theme"]]
    name = P["title"]
    lead = {"build": f"It starts with ONE ball. Every time a machine touches it, it splits. Thousands of balls later a hidden {S.lower()} appears.",
            "break": f"Behind every wall hides a {S.lower()}. The balls smash the blocks, you guess what is behind them.",
            "arena": "Pick your champion before every fight. The winners meet in the final.", "mega": f"{len(L)} levels, every one is another challenge."}[P["kind"]]
    desc = (f"{lead}\nGuess early for 3 points. How many points did you get? Write your score in the comments!\n\n" + "\n".join(ch) +
            "\n\nEvery level is a real physics simulation in 3D.\nPictures: Google Noto Emoji (Apache License 2.0), public domain flags. Sound: made with code, every note is a real touch.\n\n"
            f"#challenge #quiz #3danimation #simulation #{re.sub('[^a-z]', '', T.lower())}")
    part = v["chapter"].split(":")[0].split(" (")[0]
    st_ = {"build": f"Guess the {S.lower()} before the last ball lands!", "rewind": f"Time runs backwards: which {S.lower()} is it?", "break": "What is behind the wall?", "survive": f"Pick one! Who survives {part}?",
           "war": "Pick your team! Who takes the land?"}[v["format"]]
    meta = dict(title=name, description=desc, tags=(["3d simulation", "3d animation"] + [t for t in show.tags(P) if "2d" not in t.lower()])[:30], short_titles=[f"{st_} ({part})"[:95]], thumbnail_text=" | ".join(t for _, t in L[P["star"]]["stages"]), seed=P["seed"], chapters=ch, kind=P["kind"], theme=P["theme"], category="arena")
    lufs, peak = notes.loudness(PM.FF, video)
    PM.write_json(os.path.join(work, "meta.json"), dict(meta=meta, minutes=round(t / 60, 2), lufs=lufs, true_peak_db=peak))
    log(f"== {name}  {t / 60:.1f} min  {lufs} LUFS, peak {peak} dB")
    for f in (silent, st, wav):
        os.remove(f)
    return dict(main=video, shorts=[short], thumb=os.path.join(work, "thumbnail.jpg"), meta=meta)


def check(video, want, log=print):
    """a broken video is never uploaded: every picture is decoded once"""
    e = subprocess.run([PM.FF, "-hide_banner", "-i", video, "-vf", "blackdetect=d=0.4,freezedetect=n=-60dB:d=4", "-an", "-f", "null", "-"], capture_output=True, text=True, errors="replace")
    n = int((re.findall(r"frame=\s*(\d+)", e.stderr) or [0])[-1])
    bad = len(re.findall(r"corrupt|Invalid|error while decoding", e.stderr))
    end = want / FPS - show.OUTRO - .1                       # the end screen is words on black: only there black is fine
    black = [t for t in map(float, re.findall(r"black_start:([0-9.]+)", e.stderr)) if t < end]
    if e.returncode or bad or abs(n - want) > 2 or black:
        raise RuntimeError(f"the finished video is broken: {n} of {want} pictures, {bad} errors, black at {black[:3]} s")
    log(f"  checked: {n} pictures, no black or damaged part, longest still parts {re.findall(r'freeze_duration: ([0-9.]+)', e.stderr)[:4]}")


def keys(P):
    """what this video used up"""
    return [show.key_of(j) for j in P["levels"]] + [f"show|{P['kind']}|{P['theme']}", "title|" + P["title"].removesuffix(" | 3D")]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["plan", "chunk", "finish", "all"])
    ap.add_argument("--work", required=True)
    ap.add_argument("--minutes", type=float, default=4)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--res", default="1080p")
    ap.add_argument("--kind")
    ap.add_argument("--theme")
    ap.add_argument("--text", default="")
    ap.add_argument("--chunk", type=int)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    say = lambda *q: print(*q, flush=True)                                                                          # noqa: E731
    if a.mode in ("plan", "all"):
        P = plan(a.work, a.minutes, a.seed, a.res, text=a.text, kind=a.kind or None, theme=a.theme or None, log=say)
        if os.environ.get("GITHUB_OUTPUT"):
            with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
                f.write("chunks=" + json.dumps(list(range(len(P["chunks"]) + 1))) + "\n")
    if a.mode == "chunk":
        chunk(a.work, a.chunk, say)
    if a.mode == "finish":
        finish(a.work, log=say)
