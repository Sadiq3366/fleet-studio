"""A full video of the "lab" style, split over many machines (GitHub, see render3d.yml):

    lab_video.py plan   --work W --minutes 8 --res 1080p --memory fleet/lab_used.json --ideas fleet/ideas3d.csv
    lab_video.py chunk  --work W --chunk 7       one machine: a part of a round -> W/seg_0007.mp4 (or the thumbnail)
    lab_video.py finish --work W                 join, sound, title -> W/video.mp4, thumbnail.jpg, meta.json
Rules: no idea twice (memory file), no station twice in a video, never the same thing or setting twice in a row."""
import argparse
import csv
import glob
import json
import math
import os
import random
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.dirname(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import cv2  # noqa: E402

import lab_make as LM  # noqa: E402
import lab_hero as LH  # noqa: E402
import lab_scenes as LS  # noqa: E402

THING = dict(soft="Soft Ball", sheet="Soft Sheet", hairy="Brush Ball", balls="Balls", cubes="Cubes")
COST = dict(soft=1.0, sheet=1.0, hairy=1.5, balls=1.5, cubes=1.2)          # seconds a picture, compared with each other
TAGS = ["3d physics simulation", "satisfying video", "oddly satisfying", "physics simulation", "softbody simulation", "satisfying 3d animation", "blender simulation",
        "relaxing video", "asmr simulation", "soft body", "marble", "3d animation", "simulation", "satisfying compilation"]


def choose(ideas, used, rng, n):
    """n scenes in playing order. Strong ideas (the setting changes a lot) come first into question"""
    with open(ideas, encoding="utf-8-sig") as f:
        R = [r for r in csv.DictReader(f) if r["decision"] == "keep" and r["key"] not in used and r["status"] != "blocked"]
    rng.shuffle(R)
    R.sort(key=lambda r: -min(1.2, float(r.get("difference") or .5)) - .35 * rng.random())
    out, stations = [], set()
    count = {}
    while len(out) < n:
        for r in R:
            s, t, v = r["key"].split("|")
            if s in stations or (out and (out[-1].split("|")[1] == t or out[-1].split("|")[2] == v)):
                continue
            if count.get(t, 0) > n / 5 + 1 or count.get(v, 0) > max(3, n / 6):
                continue
            break
        else:
            raise RuntimeError("not enough unused ideas that fit the rules")
        out.append(r["key"])
        stations.add(s)
        count[t] = count.get(t, 0) + 1
        count[v] = count.get(v, 0) + 1
    return out


def name(key):
    if key in LH.SCENES:
        return LH.NAMES[key]
    s, t, v = key.split("|")
    return f"{THING[t]} vs {LS.STATIONS[s]['words']}"


def _play(a):
    key, i, j, k, work = a
    r = LM.play(key, k, os.path.join(work, f"s{i:02d}r{j}"))
    r["events"] = np.asarray(r["events"]).round(4).tolist()
    r["rub"] = [round(float(x), 4) for x in r["rub"]]
    r["deep"] = float(r["deep"])
    return i, j, r


def plan(work, minutes, seed, res, fps, ideas, memory, keys=None, machines=20, log=print):
    from concurrent.futures import ProcessPoolExecutor
    os.makedirs(work, exist_ok=True)
    seed = int(seed or random.SystemRandom().randrange(1, 2 ** 31))
    rng = random.Random(seed)
    used = set()
    if memory and os.path.isfile(memory):
        with open(memory, encoding="utf-8") as f:
            used = set(json.load(f))
    keys = (keys or [])[:int(minutes * 60 / 9) + 2] or choose(ideas, used, rng, int(minutes * 60 / 13) + 3)
    S, total, todo = [], 0.0, []
    for i, k in enumerate(keys):
        todo += [(k, i, j, x, work) for j, x in enumerate(LS.levels(k)[0])]
    R = {}
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 4) // 2)) as ex:
        for i, j, r in ex.map(_play, todo):
            R[i, j] = r
            log(f"  {keys[i]} round {j}: {r['frames'] / fps:.1f}s")
    for i, k in enumerate(keys):
        rounds = [R[i, j] for j in range(len(LS.levels(k)[0]))]
        sec = sum(r["frames"] for r in rounds) / fps
        if total >= minutes * 60:
            break
        S.append(dict(key=k, id=i, name=name(k), labels=[LS.words(LS.levels(k)[1], x) for x in LS.levels(k)[0]], rounds=rounds, seconds=sec))
        total += sec
    # chunks of about the same work, cut inside a round when it is long
    cost = lambda k: COST[k.split("|")[1]] if "|" in k else 3.0 if k.startswith("paint") else 2.0 if k == "hair_ring" else 1.3                    # noqa: E731
    parts = [(cost(s["key"]) * len(set(r["same"][a:a + 40])), si, j, a, min(r["frames"], a + 40))
             for si, s in enumerate(S) for j, r in enumerate(s["rounds"]) for a in range(0, r["frames"], 40)]
    n = min(240, max(1, machines * (3 if res == "4k" else 2)))
    lim, chunks, load = sum(p[0] for p in parts) / n, [[]], 0.0
    for c, si, j, a, b in parts:
        if load + c / 2 > lim and chunks[-1]:
            chunks.append([])
            load = 0.0
        q = chunks[-1]
        if q and q[-1][:2] == [si, j]:
            q[-1][3] = b
        else:
            q.append([si, j, a, b])
        load += c
    star = S[0] if S[0]["key"] in LH.SCENES else max(S, key=lambda s: ("|hairs" in s["key"] or "|softness" in s["key"] or "|balls|number" in s["key"], s is S[0], rng.random()))
    P = dict(seed=seed, fps=fps, res=res, scenes=S, chunks=chunks, star=S.index(star), seconds=total)
    with open(os.path.join(work, "lab_plan.json"), "w", encoding="utf-8") as f:
        json.dump(P, f)
    log(f"== {len(S)} scenes, {total / 60:.1f} min, {sum(len(set(r['same'])) for s in S for r in s['rounds'])} pictures, {len(chunks)} parts + thumbnail")
    return P


def load(work):
    with open(os.path.join(work, "lab_plan.json"), encoding="utf-8") as f:
        return json.load(f)


def chunk(work, cid, samples=None, log=print):
    from make import encoder
    P = load(work)
    work = os.path.abspath(work)
    engine = os.environ.get("STUDIO3D_ENGINE", "EEVEE")
    W, H = LM.RES[P["res"]]
    if cid == len(P["chunks"]):
        import lab_thumb
        s = P["scenes"][P["star"]]
        for j in range(len(s["rounds"])):                    # the thumbnail maker expects r0, r1 ...
            for e in (".npz", ".json"):
                os.replace(os.path.join(work, f"s{s['id']:02d}r{j}{e}"), os.path.join(work, f"r{j}{e}"))
        log(lab_thumb.make(s["key"], work, os.path.join(work, "thumbnail.jpg"), 48))
        return
    samples = samples or (8 if P["res"] == "4k" else 10 if engine == "CYCLES" else 16)
    out = os.path.join(work, f"seg_{cid:04d}.mp4")
    enc = encoder(out, W, H, P["fps"], 15)
    for n, (si, j, a, b) in enumerate(P["chunks"][cid]):
        s = P["scenes"][si]
        same = s["rounds"][j]["same"]
        stem = os.path.join(work, f"s{s['id']:02d}r{j}")
        fd = os.path.join(work, f"f{cid}_{n}")
        need = sorted(set(same[a:b]))
        t = time.time()
        LM.blender(dict(category="lab", scene=stem + ".json", sim=stem + ".npz", seed=1, fps=P["fps"], res=[W, H], engine=engine, samples=samples, motion_blur=False,
                        look="AgX - Medium High Contrast", out=fd, crop=True, frame_list=[-1] + need), os.path.join(work, f"job{cid}_{n}.json"))
        log(f"  {s['key']} round {j} pictures {a}-{b}: {(time.time() - t) / (len(need) + 1):.1f} s each")
        with open(os.path.join(fd, "info.json"), encoding="utf-8") as f:
            box = json.load(f)["boxes"]
        stage = cv2.imread(os.path.join(fd, "f_-0001.png"))
        al, sh = LM.label(stage, s["labels"][j])
        for f in range(a, b):
            c = cv2.imread(os.path.join(fd, f"f_{same[f]:05d}.png"))
            im = LM.paste(stage, c, box[same[f]], W, H) * (1 - sh)
            im = im * (1 - al) + 255 * al
            enc.stdin.write(im.astype(np.uint8)[..., ::-1].tobytes())
        for p in glob.glob(os.path.join(fd, "*.png")):
            os.remove(p)
    enc.stdin.close()
    if enc.wait():
        raise RuntimeError("video part failed")


def finish(work, log=print):
    from make import _concat, ffmpeg, mmss, mux
    from sims import notes
    P = load(work)
    segs = [os.path.join(work, f"seg_{i:04d}.mp4") for i in range(len(P["chunks"]))]
    miss = [s for s in segs if not os.path.isfile(s)]
    if miss:
        raise RuntimeError(f"{len(miss)} parts are missing, first {miss[0]}")
    silent = os.path.join(work, "silent.mp4")
    _concat(segs, silent)
    A = []
    for s in P["scenes"]:                                    # every scene equally loud, then the whole video to -14 LUFS
        R = [dict(r, events=np.array(r["events"], float).reshape(-1, 7)) for r in s["rounds"]]
        y = LM.sound(R, P["fps"], LS.mix(s["key"]))
        A.append(y / (np.sqrt(np.mean(y ** 2)) * 9 + np.abs(y).max() * .4 + 1e-6))
    wav = os.path.join(work, "a.wav")
    lufs = notes.master(ffmpeg(), np.vstack(A), wav)
    lufs = LM.join(silent, wav, os.path.join(work, "video.mp4"))
    rng = random.Random(P["seed"] + 5)
    star, t, ch = P["scenes"][P["star"]], 0.0, []
    for s in P["scenes"]:
        ch.append(f"{mmss(t)} {s['name']}")
        t += s["seconds"]
    n = len(P["scenes"])
    adj = rng.choice(["Most Satisfying", "Insanely Satisfying", "Oddly Satisfying", "Extremely Satisfying", "Super Satisfying"])
    title = f"{n} {adj} 3D Physics Simulations ({star['labels'][0]} to {star['labels'][-1].split()[-1] if star['labels'][-1].startswith('Softness') else star['labels'][-1]})"
    if len(title) > 95:
        title = f"{n} {adj} 3D Physics Simulations"
    desc = "One setting changes in every round: softness, speed, gravity, size or number. What happens at the end?\n\n" + "\n".join(ch) + \
           "\n\nEvery scene is a real physics simulation and is used in one video only.\n\n#satisfying #physics #simulation #3danimation #oddlysatisfying"
    meta = dict(title=title, description=desc, tags=TAGS, seed=P["seed"], keys=[s["key"] for s in P["scenes"]], seconds=round(t, 1), sound=str(lufs), res=P["res"])
    with open(os.path.join(work, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)
    os.remove(silent)
    log(f"== {title}  {t / 60:.1f} min  {lufs}")
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["plan", "chunk", "finish"])
    ap.add_argument("--work", default="out3d")
    ap.add_argument("--minutes", type=float, default=8)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--res", default="1080p")
    ap.add_argument("--ideas", default=os.path.join(HERE, "..", "..", "fleet", "ideas3d.csv"))
    ap.add_argument("--memory", default=os.path.join(HERE, "..", "..", "fleet", "lab_used.json"))
    ap.add_argument("--keys", help="json file with the scenes to use, in order")
    ap.add_argument("--chunk", type=int)
    a = ap.parse_args()
    lg = lambda *m: print(*m, flush=True)                                                                         # noqa: E731
    if a.mode == "plan":
        ks = json.load(open(a.keys, encoding="utf-8")) if a.keys else None
        P = plan(a.work, a.minutes, a.seed, a.res, 30, a.ideas, a.memory, ks, log=lg)
        if os.environ.get("GITHUB_OUTPUT"):
            with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
                f.write("chunks=" + json.dumps(list(range(len(P["chunks"]) + 1))) + "\n")
    elif a.mode == "chunk":
        chunk(a.work, a.chunk, log=lg)
    else:
        finish(a.work, lg)
