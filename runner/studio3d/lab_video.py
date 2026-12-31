"""A full video of the "lab" style, split over many machines (GitHub, see render3d.yml):

    lab_video.py plan   --work W --minutes 8 --res 1080p --memory fleet/lab_used.json --ideas fleet/ideas3d.csv
    lab_video.py chunk  --work W --chunk 7       one machine: a part of a round -> W/seg_0007.mp4 (or the thumbnail)
    lab_video.py finish --work W                 join, sound, title -> W/video.mp4, thumbnail.jpg, meta.json
Rules: no idea twice (memory file), no station twice in a video, never the same thing or setting twice in a row."""
import argparse
import glob
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.dirname(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import cv2  # noqa: E402

import lab_direct as LD  # noqa: E402
import lab_goal as LG  # noqa: E402
import lab_make as LM  # noqa: E402
import lab_hero as LH  # noqa: E402
import lab_mix as LX  # noqa: E402
import lab_scenes as LS  # noqa: E402

THING = dict(soft="Soft Ball", sheet="Soft Sheet", hairy="Brush Ball", balls="Balls", cubes="Cubes")
COST = dict(soft=1.0, sheet=1.0, hairy=1.5, balls=1.5, cubes=1.2)          # seconds a picture, compared with each other
TAGS = ["3d physics simulation", "satisfying video", "oddly satisfying", "physics simulation", "softbody simulation", "satisfying 3d animation", "blender simulation",
        "relaxing video", "asmr simulation", "soft body", "marble", "3d animation", "simulation", "satisfying compilation"]


SLOTS = 17.0                                                 # seconds a scene lasts on average, for the first guess


def memory_of(path):
    """fleet/lab_used.json: {"used": [ideas that were in a video], "videos": [{format, look, keys, seed}]}"""
    m = {}
    if path and os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            m = json.load(f)
    return dict(used=list(m.get("used", [])), videos=list(m.get("videos", [])))


def remember(path, P):
    """an idea is used up as soon as a video is planned with it"""
    m = memory_of(path)
    m["used"] += [k for k in (s["key"].split("@")[0] for s in P["scenes"] if not s.get("teaser")) if k not in m["used"]]
    m["videos"].append(dict(format=P["format"], look=P["look"], theme=P.get("theme"), seed=P["seed"], keys=[s["key"] for s in P["scenes"] if not s.get("teaser")]))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(m, f, indent=0, ensure_ascii=False)
        f.write("\n")


FRESH = ["liquid", "soft", "material", "cubes", "balls", "hair", "magnet", "glass", "weight", "speed", "size", "shape", "gravity"]


def more_kinds(slots, n, rng, pool=FRESH):
    """fill up to n places with the kinds this video has least of, never the same twice in a row"""
    while len(slots) < n:
        have = [q["kind"] for q in slots]
        C = [k for k in pool if not have or k != have[-1]] or list(pool)
        low = min(have.count(k) for k in C)
        slots.append(dict(slots[-1] if slots else dict(rounds=0, slow=1.35), kind=rng.choice([k for k in C if have.count(k) == low]), hue=None))
    return slots


def design(minutes, rng, mem, recipe):
    """-> format, studio look, slots [{kind, rounds, slow, hue}]. With a reference video: its kinds of scenes, number of rounds and
    speed, in a new order. Without: a format and a studio the last videos did not have"""
    last = mem["videos"][-4:]
    look = rng.choice([x for x in LX.LOOKS if x not in [v["look"] for v in last[-2:]]])
    n_ = (recipe or {}).get("studios")                       # another studio in every scene, like the reference; own ideas: in every third video
    if n_ and n_ >= 4 or not n_ and rng.random() < .35 and "every scene" not in [v["look"] for v in last[-2:]]:
        look = "every scene"
    if recipe and recipe.get("scenes"):
        W = [dict(kind=k["kind"].split("+")[0], rounds=min(5, max(3, len(k["levels"]))), hue=k.get("hue"), sec=k["seconds"]) for k in recipe["scenes"] if k["kind"].split("+")[0] in LX.KIND]
        if not W:
            raise RuntimeError("no scene of the reference video is of a kind this tool can make")
        sec = float(np.clip(recipe.get("scene_seconds") or 20, 10, 32))
        n, out = max(3, math.ceil(minutes * 60 / sec) + 1), []
        part = W[:]
        rng.shuffle(part)
        for q in part:                                       # at most two scenes of one kind: a video must not repeat itself
            if len(out) < n and sum(x["kind"] == q["kind"] for x in out) < 2:
                out.append(q)
        more_kinds(out, n, rng)
        for i in range(1, n):                                # never two of the same kind in a row, if there is a choice
            j = next((j for j in range(i, n) if out[j]["kind"] != out[i - 1]["kind"]), i)
            out[i], out[j] = out[j], out[i]
        for q in out:
            q["slow"] = float(np.clip(q["sec"] / q["rounds"] / 3.0, 1.15, 1.55))
        return "reference", look, out
    fmt = "mix"                                              # experiments with a goal (lab_goal.py); the title comes from the main scene
    slow = rng.choice([1.2, 1.35, 1.5])
    n = max(3, math.ceil(minutes * 60 / (SLOTS * slow)) + 1)
    return fmt, look, [dict(kind=k, rounds=0, slow=slow, hue=None) for k in LX.kinds_of(fmt, n, rng)]


def dress(key, slot, look, before, rng, walls=None, place=0):
    """colour, studio, rounds, slow motion. Never the colour of the scene before, never the main colour of the reference scene"""
    away = lambda c: slot.get("hue") is None or min(abs(LX.HUE[c] - slot["hue"]), 360 - abs(LX.HUE[c] - slot["hue"])) > 40        # noqa: E731
    if look == "every scene":
        look = rng.choice([x for x in LX.LOOKS if x not in [walls.get(place + i) for i in (-3, -2, -1, 1, 2, 3)]])
        walls[place] = look
    c = rng.choice([x for x in LX.COLOURS if x not in before[-2:] and away(x) and x not in LX.CLASH.get(look, [])] or [x for x in LX.COLOURS if x not in LX.CLASH.get(look, [])])
    before.append(c)
    return f"{key}@{c},{look}" + (f",r{slot['rounds']}" if slot["rounds"] else "") + f",x{slot['slow']:.2f}"


def name(key):
    if LG.is_goal(key):
        return LG.name(key)
    if key in LH.SCENES:
        return LH.NAMES[key]
    if LX.is_mix(key):
        return LX.name(key)
    s, t, v = key.split("|")
    return f"{THING[t]} vs {LS.STATIONS[s]['words']}"


def _play(a):
    key, i, j, k, work = a
    r = LM.play(key, k, os.path.join(work, f"s{i:02d}r{j}"))
    r["events"] = np.asarray(r["events"]).round(4).tolist()
    r["rub"] = [round(float(x), 4) for x in r["rub"]]
    r["deep"], r["level"] = float(r["deep"]), str(k)
    return i, j, r


def share(parts, n, most=250):
    """the pieces (cost, scene, round, from, to) in order -> about n chunks of the same work, never more than GitHub can start (256)"""
    lim = sum(p[0] for p in parts) / n
    while True:
        chunks, load = [[]], 0.0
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
        if len(chunks) <= most:
            return chunks
        lim *= 1.04


def plan(work, minutes, seed, res, fps, memory, keys=None, recipe=None, machines=20, log=print):
    """choose ideas, play them all, throw the weak ones away (and try another machine), cut the video into parts"""
    from concurrent.futures import ProcessPoolExecutor
    os.makedirs(work, exist_ok=True)
    seed = int(seed or random.SystemRandom().randrange(1, 2 ** 31))
    rng, mem = random.Random(seed), memory_of(memory)
    if keys:
        fmt, look, slots = "mix", "beige", [dict(key=k) for k in keys]
    else:
        fmt, look, slots = design(minutes, rng, mem, recipe)
    used, taken, colours, walls, idn, good, order, dresses = set(mem["used"]), set(), [], {}, 0, {}, [], []
    style = LD.theme(mem, rng)
    log(f"== style {style}")
    log(f"== format {fmt}, studio {look}, {len(slots)} places: {[q.get('kind') or q['key'] for q in slots]}")
    for attempt in range(9):
        with ProcessPoolExecutor(max(1, os.cpu_count() or 4)) as ex:     # new helpers every time: a crashed one stops only this try
            todo = []
            for p, q in enumerate(slots):
                if p in good or (keys and attempt):
                    continue
                if keys:
                    key = q["key"]
                else:
                    try:
                        key = LD.choose(q["kind"] if fmt == "reference" else None, order, mem, used, rng)
                    except RuntimeError as e:
                        log(f"  {e}")
                        continue
                    used.add(key)
                    order.append(LG.parse(key)[0])
                    key = LD.dress(key, q if fmt == "reference" else dict(q, rounds=3 if order[-1] in LD.CALM else rng.choice([0, 0, 0, 3])), dresses, mem, rng, style)
                todo.append((p, idn, key))
                idn += 1
            jobs = {(i, j): ex.submit(_play, (k, i, j, x, work)) for _, i, k in todo for j, x in enumerate(LS.levels(k)[0])}
            for p, i, k in todo:
                n = len(LS.levels(k)[0])
                try:
                    rounds = [jobs[i, j].result()[2] for j in range(n)]
                    stems, score = [os.path.join(work, f"s{i:02d}r{j}") for j in range(n)], 3.0
                    if LG.is_goal(k):
                        why, keep, diff, facts = LD.judge(rounds, stems, LG.ALL[LG.parse(k)[0]]["kind"])
                        score = diff
                        if not why and len(keep) < n and not keys:       # rounds that only repeat the one before go
                            at = [LG.ALL[LG.parse(k)[0]]["levels"].index(LS.levels(k)[0][x]) for x in keep]
                            LD.thin(work, i, keep)
                            k, rounds, n = k + ",k" + "-".join(map(str, at)), [rounds[x] for x in keep], len(keep)
                    else:
                        why, diff = LX.judge(rounds, stems) if LX.is_mix(k) else ("", 1)
                except Exception as e:                       # noqa: BLE001  one bad idea must not stop the video
                    why, diff = f"error {e!r}"[:200], 0
                log(f"  {'ok  ' if not why else 'no  '}{k}  {diff:.2f}  {why or [round(r['frames'] / fps, 1) for r in rounds]}")
                if why and not keys:
                    order.remove(LG.parse(k)[0]) if len(order) > len(LG.ALL) - 3 else None
                    for f in glob.glob(os.path.join(work, f"s{i:02d}r*")):
                        os.remove(f)
                elif why:
                    raise RuntimeError(f"{k}: {why}")
                else:
                    if LG.is_goal(k):
                        LD.frame([os.path.join(work, f"s{i:02d}r{j}") for j in range(n)])
                    good[p] = dict(key=k, id=i, name=name(k), labels=[LS.words(LS.levels(k)[1], x) for x in LS.levels(k)[0]], rounds=rounds, score=score, seconds=sum(r["frames"] for r in rounds) / fps)       # the slow motion comes on top
            if keys:
                break
            length = sum(s["seconds"] + 5 for s in good.values())
            if attempt < 5 and len(good) == len(slots) and length < minutes * 60:     # rounds were short: more scenes
                n = len(slots) + math.ceil((minutes * 60 - length) / max(8, length / len(good)))
                pool = FRESH if fmt == "reference" else list(LX.FORMATS[fmt][0])
                more_kinds(slots, n, rng, pool)
                log(f"  {length:.0f} s so far: {n - len(good)} more")
            elif len(good) == len(slots) or attempt > 3 and length >= minutes * 60:
                break
    S, total = [], 0.0
    for p in sorted(good):
        if total >= minutes * 60:
            break
        S.append(good[p])
        total += good[p]["seconds"] + 5
    if not keys:
        S = LD.order(S, rng)
    views = rng.sample(list(LD.ANGLES), len(LD.ANGLES))      # another place for the camera in every replay
    for x, s in enumerate(S):                                # the best second of every scene again in slow motion
        if LG.is_goal(s["key"]):
            j = len(s["rounds"])
            stem = os.path.join(work, f"s{s['id']:02d}r")
            r = LD.replay(f"{stem}{j - 1}", f"{stem}{j}", s["rounds"][-1], rng, view=LD.view_of(LG.parse(s["key"])[0], views[x % len(views)]))
            if r:
                s["rounds"].append(r)
                s["labels"].append(s["labels"][-1])
                s["seconds"] += r["frames"] / fps
    if not keys and len(S) >= 3:                             # the first two seconds: a look at the biggest moment of the finale
        s = S[-1]
        q = os.path.join(work, f"s{idn:02d}r0")
        r = LD.replay(os.path.join(work, f"s{s['id']:02d}r{len(s['rounds']) - (2 if s['rounds'][-1].get('replay') else 1)}"), q, next(x for x in s["rounds"][::-1] if not x.get("replay")), rng, slow=1.5, seconds=3.6)
        if r:
            S.insert(0, dict(key=s["key"], id=idn, name=s["name"], labels=s["labels"][-1:], rounds=[r], score=0, seconds=r["frames"] / fps, teaser=True))
    total = sum(s["seconds"] for s in S)
    if not S or total < .55 * minutes * 60:
        raise RuntimeError(f"only {total:.0f} s of good scenes for {minutes} minutes")
    keep = {s["id"] for s in S}
    for f in glob.glob(os.path.join(work, "s[0-9]*r[0-9]*.*")):   # what is not shown need not travel to the render machines
        if int(os.path.basename(f)[1:].split("r")[0]) not in keep:
            os.remove(f)
    # chunks of about the same work, cut inside a round when it is long
    wet = {"pond", "splash", "lavaflow", "meteor", "lawn", "roller", "melt", "tower", "statue", "tank", "dam", "spinpaint"}
    cost = lambda k: (3.0 if LG.parse(k)[0] in wet or LG.parse(k)[0].endswith((".paint", ".water", ".lava")) else 2.0 if "brush" in k else 1.3) if LG.is_goal(k) else COST[k.split("|")[1]] if "|" in k else 3.0 if k.startswith("paint") or "/liquid/" in k else 2.0 if k == "hair_ring" or "/hairy/" in k else 1.3   # noqa: E731
    step = 12 if res == "4k" else 40                         # a 4K picture of glass or paint can take minutes on a slow machine
    parts = [(cost(s["key"]) * len(set(r["same"][a:a + step])), si, j, a, min(r["frames"], a + step))
             for si, s in enumerate(S) for j, r in enumerate(s["rounds"]) for a in range(0, r["frames"], step)]
    n = min(225, max(1, machines * (12 if res == "4k" else 2)))
    chunks = share(parts, n)
    best = ("/liquid/thickness", "/solid/softness", "/solid/material", "/jelly/", "/hairy/hairs", "/glass/")          # what looks best in the thumbnail
    main = [s for s in S if not s.get("teaser")]
    star = main[0] if main[0]["key"] in LH.SCENES or LG.is_goal(S[0]["key"]) else min(main[:8], key=lambda s: next((i for i, b in enumerate(best) if b in s["key"]), 9))
    P = dict(format=fmt, look=look, theme=style, source=(recipe or {}).get("source"), seed=seed, fps=fps, res=res, scenes=S, chunks=chunks, star=S.index(star), seconds=total)
    if style.get("thumb") == "worlds":                       # three different scenes in the thumbnail, if the video has them
        import lab_thumb
        P["worlds"] = lab_thumb.three_worlds(S, P["star"])
    with open(os.path.join(work, "lab_plan.json"), "w", encoding="utf-8") as f:
        json.dump(P, f)
    log(f"== {len(S)} scenes, {total / 60:.1f} min, {sum(len(set(r['same'])) for s in S for r in s['rounds'])} pictures, {len(chunks)} parts + thumbnail")
    return P


def short(work, sec=55, log=print):
    """a vertical Short from the finished video: the best scene, middle of the picture, words drawn again (the old ones are outside)"""
    from make import encoder, ffmpeg
    P = load(work)
    order = [P["star"]] + [i for i, s in enumerate(P["scenes"]) if i != P["star"] and not s.get("teaser")]
    start = np.cumsum([0] + [sum(r["frames"] for r in s["rounds"]) for s in P["scenes"]])
    W, H = (2160, 3840) if P["res"] == "4k" else (1080, 1920)
    take, n = [], 0
    for i in order:                                          # whole scenes only
        m = int(start[i + 1] - start[i])
        if (n + m) / P["fps"] <= sec:
            take.append(i)
            n += m
        if n / P["fps"] > 28:
            break
    if not take:
        return None
    c = cv2.VideoCapture(os.path.join(work, "video.mp4"))
    miss, last = 0, b""
    silent, out = os.path.join(work, "short_silent.mp4"), os.path.join(work, "short1.mp4")
    enc = encoder(silent, W, H, P["fps"], 17)
    for i in take:
        s = P["scenes"][i]
        c.set(cv2.CAP_PROP_POS_FRAMES, int(start[i]))
        for j, r in enumerate(s["rounds"]):
            al = None
            for _ in range(r["frames"]):
                ok, f = c.read()
                if not ok:                                   # the reader may lose the very last pictures: hold the one before
                    miss += 1
                    if al is None or miss > 5:
                        raise RuntimeError("the finished video is shorter than its plan")
                    enc.stdin.write(last)
                    continue
                h, w = f.shape[:2]
                q = int(h * 9 / 16) // 2 * 2
                f = cv2.resize(f[:, (w - q) // 2:(w + q) // 2], (W, H), interpolation=cv2.INTER_CUBIC)
                if al is None:                               # in a replay the sign SLOW MOTION stands there already
                    al, sh = LM.label(f, "" if r.get("replay") else s["labels"][j])
                    y = np.nonzero((np.maximum(al, sh) > .002).reshape(H, -1).any(1))[0]
                    y0, y1 = (int(y[0]), int(y[-1]) + 1) if len(y) else (0, 1)           # only the lines with words
                    A, B = ((1 - sh) * (1 - al))[y0:y1].astype(np.float32), (255 * al)[y0:y1].astype(np.float32)
                f[y0:y1] = (f[y0:y1] * A + B).astype(np.uint8)
                last = f[..., ::-1].tobytes()
                enc.stdin.write(last)
    enc.stdin.close()
    if enc.wait():
        raise RuntimeError("the Short failed")
    cut = "".join(f"[1:a]atrim={start[i] / P['fps']:.4f}:{start[i + 1] / P['fps']:.4f},asetpts=N/SR/TB[a{n}];" for n, i in enumerate(take))
    subprocess.run([ffmpeg(), "-y", "-loglevel", "error", "-i", silent, "-i", os.path.join(work, "video.mp4"), "-filter_complex",
                    cut + "".join(f"[a{n}]" for n in range(len(take))) + f"concat=n={len(take)}:v=0:a=1[a]", "-map", "0:v", "-map", "[a]", "-c:v", "copy",
                    "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", out], check=True)
    os.remove(silent)
    log(f"== Short: {[P['scenes'][i]['name'] for i in take]}, {n / P['fps']:.0f} s")
    return out


def load(work):
    with open(os.path.join(work, "lab_plan.json"), encoding="utf-8") as f:
        return json.load(f)


def dip(s, j, f, si, n):
    """light of one picture: a short soft dip between two scenes, so that one clearly ends before the next begins"""
    left = s["rounds"][j]["frames"] - 1 - f
    out = min(1.0, (left + 1) / 9) if j == len(s["rounds"]) - 1 and si < n - 1 else 1.0
    into = min(1.0, (f + 1) / 6) if j == 0 and si > 0 else 1.0
    return .22 + .78 * min(out, into) ** 1.5


def chunk(work, cid, samples=None, log=print):
    from make import encoder
    P = load(work)
    work = os.path.abspath(work)
    engine = os.environ.get("STUDIO3D_ENGINE", "EEVEE")
    W, H = LM.RES[P["res"]]
    if cid == len(P["chunks"]):
        import lab_thumb
        s, badge = P["scenes"][P["star"]], ("4K", P["fps"] if P["fps"] > 30 else 0) if P["res"] == "4k" else None
        if P.get("worlds"):
            items = []
            for i, w in P["worlds"]:                         # the strongest round of three scenes
                q = P["scenes"][i]
                j = max(x for x, r in enumerate(q["rounds"]) if not r.get("replay"))
                items.append((os.path.join(work, f"s{q['id']:02d}r{j}"), w, LG.parse(q["key"])[0] in LD.WIDE, LG.parse(q["key"])[0]))
            log(lab_thumb.worlds(items, work, os.path.join(work, "thumbnail.jpg"), LG.parse(s["key"])[2]["look"], 48, badge))
            return
        for j in range(len(s["rounds"])):                    # the thumbnail maker expects r0, r1 ...
            for e in (".npz", ".json"):
                shutil.copy(os.path.join(work, f"s{s['id']:02d}r{j}{e}"), os.path.join(work, f"r{j}{e}"))
        log(lab_thumb.make(s["key"], work, os.path.join(work, "thumbnail.jpg"), 48, badge, (P.get("theme") or {}).get("thumb", "three")))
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
        slow = s["rounds"][j].get("slow_until", 0)
        if slow:
            sign, cover = LM.slow_sign(W, H)
        for f in range(a, b):
            c = cv2.imread(os.path.join(fd, f"f_{same[f]:05d}.png"))
            im = LM.paste(stage, c, box[same[f]], W, H) * (1 - sh)
            im = im * (1 - al) + 255 * al
            if slow and f < slow + 8:                        # the sign is there as long as the picture is slow
                q = cover * min(1.0, (f + 1) / 7, (slow + 8 - f) / 8)
                im = im * (1 - q) + sign * q
            im = im * dip(s, j, f, si, len(P["scenes"]))
            enc.stdin.write(im.astype(np.uint8)[..., ::-1].tobytes())
        for p in glob.glob(os.path.join(fd, "*.png")):
            os.remove(p)
    enc.stdin.close()
    if enc.wait():
        raise RuntimeError("video part failed")


POWER = ["Insane", "Unreal", "Mind-Blowing", "Most Satisfying", "Hypnotic", "Crazy Realistic", "Extremely Satisfying", "Unbelievable", "Ultra Realistic", "Oddly Satisfying", "Super Satisfying", "Jaw-Dropping"]


def headline(star, n, P, rng):
    """what people search for ("3D physics simulation", "satisfying") first, a strong word, then what is special in this video.
    "4K" and "60FPS" and the minutes only when they are true"""
    sign = " ".join((["4K"] if P["res"] == "4k" else []) + (["60FPS"] if P["fps"] >= 60 else []))
    w, who, m = rng.choice(POWER), star["name"].split(": ", 1)[-1], round(P["seconds"] / 60)
    a, b = (re.sub(r"^(Softness|Thickness|Drop|Magnet|Grass) ", "", star["labels"][x]) for x in (0, -1))
    T = []
    if P.get("worlds"):                                      # the thumbnail shows three scenes: the title names them
        x, y, z = [q[1].title() for q in P["worlds"]]
        T = [f"{w} 3D Physics Simulations | {x}, {y} & {z}", f"{x} vs {y} vs {z} | {w} 3D Physics Simulation"]
        if m >= 3:
            T += [f"{m} Minutes of {w} 3D Physics Simulations | {x}, {y} & {z}", f"{m} Minutes of Satisfying 3D Simulations | {x}, {y} & {z}"]
    if not T:
        T = [f"{w} 3D Physics Simulations | {who}", f"{who} {a} vs {b} | {w} 3D Physics Simulation" if who[-1] != "?" else f"{a} vs {b}: {who} | {w} 3D Physics Simulation",
             f"{w} 3D Physics Simulation Compilation | {who}", f"{w} 3D Physics Simulations Showcase | {who}", f"Wait for {b}! {who} | {w} 3D Simulation"]
        if m >= 3:
            T.append(f"{m} Minutes of {w} 3D Physics Simulations | {who}")
    rng.shuffle(T)
    if sign:
        T = [f"{t} | {sign}" for t in T]
    return next((t for t in T if len(t) <= 90), min(T, key=len)[:98])


TOPIC = dict(soft=["soft body simulation", "jelly simulation"], liquid=["fluid simulation", "liquid simulation"], hair=["grass simulation", "hair simulation"], magnet=["magnet simulation", "magnetic balls"],
             glass=["glass breaking simulation"], cubes=["cubes simulation", "destruction simulation"], balls=["ball simulation", "marble run"], weight=["1 kg vs 100 kg", "impact simulation"],
             speed=["speed comparison", "3d comparison"], height=["drop test simulation"], chain=["domino simulation"])


def seo(S, m, res):
    """-> first lines of the description, tags: what is really in this video"""
    kinds = []
    for s in S:
        k = LG.ALL[LG.parse(s["key"])[0]]["kind"] if LG.is_goal(s["key"]) else None
        if k and k not in kinds:
            kinds.append(k)
    topics = [t for k in kinds for t in TOPIC.get(k, [])]
    say = [TOPIC[k][0] for k in kinds if k in TOPIC and "vs" not in TOPIC[k][0]][:4]
    top = f"{len(S)} satisfying 3D physics simulations" + (f" in {res.upper()}" if res == "4k" else "") + (f": {', '.join(say)} and more." if say else ".")
    tags, size = [], 0
    for t in TAGS[:4] + topics + TAGS[4:] + (["4k satisfying video"] if res == "4k" else []):
        if t not in tags and size + len(t) + 3 < 450:        # YouTube takes 500 letters
            tags.append(t)
            size += len(t) + 3
    return top + " In every scene one thing changes from round to round - watch until the last round, it is the strongest one.", tags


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
        if not s.get("teaser"):                              # the look at the finale belongs to the first chapter
            ch.append(f"{mmss(t if ch else 0)} {s['name']}")
        t += s["seconds"]
    n = len(ch)
    title = headline(star, n, P, rng)
    top, tags = seo([s for s in P["scenes"] if not s.get("teaser")], round(t / 60), P["res"])
    desc = top + "\n\n" + "\n".join(ch) + \
           "\n\nEvery scene is a real physics simulation and is used in one video only.\n\n#satisfying #physics #simulation #3danimation #oddlysatisfying"
    meta = dict(title=title, description=desc, tags=tags, seed=P["seed"], short_titles=[f"{star['name']}: {star['labels'][-1]}"[:88]], thumbnail_text=" | ".join(q[1] for q in P["worlds"]) if P.get("worlds") else star["labels"][-1],
                format=P.get("format"), look=P.get("look"), source=P.get("source"), keys=[s["key"] for s in P["scenes"] if not s.get("teaser")], seconds=round(t, 1), sound=str(lufs), res=P["res"])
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
    ap.add_argument("--recipe", help="json file from lab_ref.py: the idea of a reference video")
    ap.add_argument("--memory", default=os.path.join(HERE, "..", "..", "fleet", "lab_used.json"))
    ap.add_argument("--keys", help="json file with the scenes to use, in order")
    ap.add_argument("--chunk", type=int)
    a = ap.parse_args()
    lg = lambda *m: print(*m, flush=True)                                                                         # noqa: E731
    if a.mode == "plan":
        ks = json.load(open(a.keys, encoding="utf-8")) if a.keys else None
        rc = json.load(open(a.recipe, encoding="utf-8")) if a.recipe else None
        P = plan(a.work, a.minutes, a.seed, a.res, 30, a.memory, ks, rc, log=lg)
        if os.environ.get("GITHUB_OUTPUT"):
            with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
                f.write("chunks=" + json.dumps(list(range(len(P["chunks"]) + 1))) + "\n")
    elif a.mode == "chunk":
        chunk(a.work, a.chunk, log=lg)
    else:
        finish(a.work, lg)
        short(a.work, log=lg)
