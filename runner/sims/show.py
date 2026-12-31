"""CHALLENGE VIDEOS (2D): one strong idea per video, levels from EASY to BOSS, the viewer guesses along.

  build   one ball becomes thousands and builds a hidden picture     (34 machines, 6 films played backwards)
  break   what is behind the wall of blocks?                         (10 ways to break it)
  arena   pick your champion: fights and colour wars, final of the winners   (10 fights, 7 wars)
  mega    every level another kind of challenge
times 15 themes (562 pictures). A reference link chooses kind, theme and length. Nothing is used twice: fleet/pro_memory.json.

    python show.py --out ../../out/x --minutes 2 --res 1080p [--kind build --theme flags]
"""
import hashlib
import pickle
import tempfile
import argparse
import json
import math
import os
import random
import re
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

import board as B  # noqa: E402
import build  # noqa: E402
import games2 as G  # noqa: E402
import notes  # noqa: E402
import pro_make as PM  # noqa: E402
import pure  # noqa: E402
import quiz  # noqa: E402
import scenes2 as S2  # noqa: E402
import swarm  # noqa: E402

FPS = 60
KINDS = ("build", "break", "arena", "mega")
SHAPES = [s for s in swarm.SHAPES]
SHAPES = [q for q in SHAPES if not q.startswith("look_")]     # those are for the satisfying videos (pure.py)
QUIZ = ("build", "rewind", "break")
INTRO, OUTRO = 3.0, 6.0
# words of a reference video -> kind and theme
KIND_WORDS = [("arena", r"surviv|eliminat|last (one|ball)|battle|fight|\bwars?\b|territor|champion|tournament|who wins|arena|knock|escape|race"),
              ("break", r"break|brick|block|smash|destroy|wall|dig|erase|uncover|scratch"),
              ("build", r"build|split|doubl|multipl|\b1 ball|one ball|balls? (become|makes?|fill)|every (bounce|hit|touch)|reveal|guess|laser|fill")]
THEME_WORDS = [("flags", r"\bflags?\b|countr|country ?ball|nation"), ("animals", r"animal|\bdog|\bcat\b|\blions?\b|\bzoo\b"), ("ocean", r"ocean|\bsea\b|shark|\bfish"), ("birds and bugs", r"\bbirds?\b|insect|\bbugs?\b"),
               ("fruits", r"fruit|vegetable|watermelon|apple"), ("sweets", r"candy|sweet|dessert|ice cream|donut|cake"), ("food", r"\bfood|burger|pizza"), ("vehicles", r"\bcars?\b|vehicle|truck|train"),
               ("sports", r"sport|football|soccer|basketball"), ("space and weather", r"planet|space|solar|galaxy|\bmoon"), ("monsters", r"monster|ghost|zombie|halloween|christmas|dragon"),
               ("places", r"landmark|city|cities|building"), ("plants", r"flower|plant|tree"), ("music and toys", r"music|\btoys?\b|instrument"), ("things", r"object|emoji|logo")]


def read_link(text):
    """title, chapters and description of the reference video -> (kind, theme); None where it does not say"""
    t = (text or "").lower()
    head = t.split("\n")[0]
    count = lambda rx: 3 * len(re.findall(rx, head)) + min(6, len(re.findall(rx, t)))                                 # noqa: E731
    k = max(((count(rx), n) for n, rx in KIND_WORDS), key=lambda q: q[0])
    h = max(((count(rx), n) for n, rx in THEME_WORDS), key=lambda q: q[0])
    return k[1] if k[0] else None, h[1] if h[0] > 1 else None


GAME = (r"guess|\bquiz|\bflags?\b|countr|surviv|battle|eliminat|territor|tournament|champion|who (wins|will)|last .{0,20}standing|build(s|ing)? (a|the|this|every)\b|"
        r"(break|smash|destroy).{0,20}(brick|block|wall)|(brick|block)s? (break|smash)")


def choose(used, rng, text="", calm=False):
    """a kind and a theme that did not come together before (or the longest time ago). calm = satisfying videos without a quiz are possible"""
    kind, theme = read_link(text)
    shows = [tuple(u.split("|")[1:3]) for u in used if u.startswith("show|")]
    if calm:
        head = (text or "").lower().split("\n")[0]
        if (head and not re.search(GAME, head)) or (not head and [s[0] for s in shows[-2:]].count("pure") < 2):
            return "pure", "pure"                            # no link: two satisfying videos, then a challenge
        shows = [s for s in shows if s[0] != "pure"]
    age = {s: i for i, s in enumerate(shows)}
    last = [s[1] for s in shows[-(4 if not theme else 1):]]
    love = {"animals": 3, "monsters": 3, "food": 2, "vehicles": 2, "flags": 2, "sports": 2}
    C = [(k, t) for k in KINDS for t in quiz.THEMES if (not kind or k == kind) and (not theme or t == theme)]
    C = [c for c in C if c[1] not in last] or ([(k, t) for k in KINDS for t in quiz.THEMES if (not kind or k == kind) and t not in last] if theme else C)
    if not kind and shows:                                   # never the same kind of video twice in a row
        C = [c for c in C if c[0] != shows[-1][0]] or C
    return min(C, key=lambda c: (age.get(c, -1), -love.get(c[1], 0) - 7 * rng.random()))


# ---------------------------------------------------------------- planning
def prepare(job):
    """find a good simulation for one level (no pictures). Tries other arenas when the first does not fit"""
    j = dict(job)
    t0, best = time.process_time(), None
    rng = random.Random(j["seed"])
    try:
        for n in range(12 if j["format"] == "rewind" else 4):
            sh = j["shape"] if not n else rng.choice(SHAPES)
            f, m, s = j["format"], j["machine"], rng.randrange(1, 2 ** 31)
            if f == "pure":
                bad, more = pure.tune(j, rng)
                if best is None or bad < best[0]:
                    best = (bad, j["shape"], more["sim"], more["speed"])
                if bad < 7 or time.process_time() - t0 > 100:
                    break
                continue
            if f == "build":
                q = build.tune(m, sh, j["balls"], s, j["goal"], 6 if j["balls"] < 7000 else 3)
            elif f == "rewind":
                q = (0 if build.drain(sh, j["balls"], s, m).full_at > 13 else 8, s, 1.0)     # too short to guess: another arena
            elif f == "break":
                q = G.tune_smash(m, sh, j["size"], s, j["goal"])
            elif f == "survive":
                q = G.tune_fight(m, len(j["players"]), s, j["goal"])
            else:
                q = G.tune_war(m, sh, len(j["players"]), j["size"], s, j["secs"])
            if best is None or q[0] < best[0]:
                best = (q[0], sh, q[1], q[2])
            if q[0] < 7 or time.process_time() - t0 > 240:
                break
        j.update(shape=best[1], sim=best[2], speed=best[3], bad=round(best[0], 1))
        s = scene(j)
        j.update(length=s.length, bad=round(best[0], 1), code=s.code, chapter=s.chapter(), rule=s.rule)
        if best[0] > 25:
            j["error"] = f"no good simulation ({best[0]:.0f})"
    except Exception as e:                                   # noqa: BLE001  one bad level must not stop the video
        j["error"] = repr(e)[:200]
    j["cpu"] = round(time.process_time() - t0)
    return j


SAVED = os.path.join(tempfile.gettempdir(), "fleet_games")


def scene(j):
    """the game of one level. It is played once and saved: played again, a long game can end differently on some machines,
    and then another winner than the planned one would be drawn"""
    pure.use(j.get("style"))
    key = {k: j.get(k) for k in ("format", "machine", "shape", "theme", "seed", "sim", "speed", "balls", "size", "secs", "players", "code", "options", "style") if k != "code" or j["format"] in QUIZ or j["format"] == "pure"}
    path = os.path.join(SAVED, hashlib.md5(json.dumps(key, sort_keys=True).encode()).hexdigest() + ".pkl")
    if os.path.isfile(path):
        with open(path, "rb") as f:
            s = pickle.load(f)
        s.job = j
        for k in ("grade", "points", "level", "of", "solved"):
            if k in j:
                setattr(s, k, j[k])
        return s
    s = play(j)
    os.makedirs(SAVED, exist_ok=True)
    for f in os.listdir(SAVED):                              # games of old videos
        f = os.path.join(SAVED, f)
        try:
            if time.time() - os.path.getmtime(f) > 86400:
                os.remove(f)
        except OSError:
            pass
    tmp = f"{path}.{os.getpid()}"
    with open(tmp, "wb") as f:
        pickle.dump(s, f, 4)
    os.replace(tmp, path)
    return s


def play(j):
    if j["format"] == "pure":
        return pure.scene(j)
    return {"build": S2.Build, "rewind": S2.Build, "break": G.Break, "survive": G.Survive, "war": G.War}[j["format"]](j)


MAIN = {"build": ("build", "rewind"), "break": ("break",), "arena": ("survive", "war")}
BONUS = {"build": (4, ("break", "survive", "war")), "break": (3, ("build", "survive", "rewind", "war")), "arena": (4, ("build", "break"))}      # every n-th level is a surprise


def core(P):
    """how many levels are of the kind the title names (the bonus levels are not counted)"""
    return sum(j["format"] in MAIN.get(P["kind"], (j["format"],)) for j in P["levels"])


def wanted(text):
    """machines, weapons and fights that the words of the reference name: (format, key)"""
    t, out = (text or "").lower(), set()
    skip = {"ball", "balls", "wall", "walls", "full", "more", "every", "color", "colour", "back", "side", "door", "corner", "arena", "time", "magnet", "speed", "reverse"}
    for f, D in (("build", {k: q[5] for k, q in build.M.items()}), ("rewind", {k: q[1] for k, q in build.DRAINS.items()}), ("break", {k: q[1] for k, q in G.WEAPONS.items()}),
                 ("survive", {k: q[1] for k, q in G.FIGHTS.items()}), ("war", {k: q[1] for k, q in G.WARS.items()})):
        for k, name in D.items():
            for w in set(re.findall(r"[a-z]{3,}", (k + " " + name).lower().replace("_", " "))) - skip - {"the"}:
                if re.search(rf"\b{re.escape(w.rstrip('s'))}s?\b", t):
                    out.add((f, k))
    return out


def draft(kind, theme, n, used, rng, text=""):
    """n levels: format, machine, arena, picture. Pictures and level ideas from earlier videos are left out as long as there are new ones"""
    old = [u for u in used if u.startswith("c|")]
    seen = {u: i for i, u in enumerate(old)}
    fresh = lambda L, key: sorted(L, key=lambda x: (max([seen[u] for u in old if key(x) in u] or [-1]), rng.random()))      # noqa: E731
    ways = {"build": [("build", m) for m in build.M] , "break": [("break", m) for m in G.WEAPONS], "arena": [("survive", m) for m in G.FIGHTS] + [("war", m) for m in G.WARS]}
    ways["build"] += [("rewind", m) for m in build.DRAINS]
    ways["mega"] = ways["build"] + ways["break"] * 2 + ways["arena"] * 2
    pool = list(dict.fromkeys(ways[kind]))
    # what this theme had longest ago comes first; formats well mixed
    W, count = [], {}
    order = fresh(pool, lambda w: f"|{w[0]}|{w[1]}|")
    like = wanted(text)
    order.sort(key=lambda w: w not in like)                  # what the link shows comes first
    if kind == "mega":
        quota = {"build": .30, "rewind": .10, "break": .22, "survive": .22, "war": .16}
    else:
        quota = {"build": .84, "rewind": .16, "break": 1, "survive": .6, "war": .4}
    while len(W) < n:
        c = [w for w in order if W.count(w) == min(W.count(x) for x in order if x[0] == w[0])]
        c = sorted(c, key=lambda w: (count.get(w[0], 0) + .5) / quota[w[0]])
        c = [w for w in c if not W or kind not in ("mega", "arena") or w[0] != W[-1][0] or len({x[0] for x in pool}) == 1] or c
        w = c[0]
        W.append(w)
        count[w[0]] = count.get(w[0], 0) + 1
    if kind in BONUS and n >= 5:
        step, guests = BONUS[kind]
        step *= 2 if read_link(text)[0] == kind else 1       # a link asked for this kind: fewer surprises
        more = {g: fresh(list(dict.fromkeys(w for w in ways["mega"] if w[0] == g)), lambda w: f"|{w[0]}|{w[1]}|") for g in guests}
        g = rng.randrange(len(guests))
        for k, i in enumerate(range(step - 1, n - 1, step)):
            q = more[guests[(g + k) % len(guests)]]
            W[i] = q.pop(0)
            q.append(W[i])
    codes = list(quiz.names(theme))
    pics = fresh(codes, lambda c: f"|{theme}|{c}")
    names = quiz.names(theme)
    J, shapes = [], []
    if kind == "build" and theme == "flags":                 # wide arenas show whole flags
        bag = SHAPES + ["wide"] * 4 + ["circle"] * 3
    else:
        bag = SHAPES + ["circle"] * 2
    for i, (f, m) in enumerate(W):
        u = i / max(1, n - 1)
        boss = i == n - 1 and n > 2
        grade = "BOSS" if boss else "EASY" if u < .3 else "MEDIUM" if u < .65 else "HARD"
        sh = rng.choice([s for s in bag if s not in shapes[-2:]])
        if i == 0:
            sh = "circle"
        shapes.append(sh)
        j = dict(format=f, machine=m, shape=sh, theme=theme, seed=rng.randrange(1, 2 ** 31), level=i + 1, of=n, grade=grade)
        j["points"] = 3
        if f in QUIZ:
            c = pics.pop(0) if pics else rng.choice(codes)
            o = [c] + quiz.wrong(c, theme, rng, {"EASY": .15, "MEDIUM": .6}.get(grade, .97))
            rng.shuffle(o)
            j.update(code=c, options=o)
        if f in ("build", "rewind"):
            j.update(balls=int(rng.uniform(2600, 3400) + 3300 * u) // 100 * 100 if not boss else (9000 if theme == "flags" else 8000), goal=(17 + 3 * rng.random()) if not boss else 23)
            if boss and f == "build":
                j["shape"] = "wide" if theme == "flags" else rng.choice(["circle", "hexagon", "square"])
        elif f == "break":
            j.update(size=24 if not boss else 17, goal=17 + 3 * rng.random() + (5 if boss else 0))
        else:
            k = (10 if not boss else 12) if f == "survive" else rng.choice([3, 4, 4, 5, 6])
            p = rng.sample(pics if len(pics) >= k else codes, k)
            j.update(players=p, names=[names[c] for c in p], goal=20 + 4 * rng.random(), size=20, secs=19 + 3 * rng.random())
        J.append(j)
    return J


def calm_draft(n, used, rng, text):
    """the scenes of a satisfying video: what the link shows comes more often"""
    t = (text or "").lower()
    like = [k for k, rx in pure.WORDS.items() if re.search(rx, t.split("\n")[0])] or [k for k, rx in pure.WORDS.items() if re.search(rx, t)]
    seen = [u for u in used if u.startswith("c|pure|")]
    G_ = pure.ideas(rng, seen, like if len(like) < 4 else ())
    return [dict(next(G_), format="pure", theme="pure", seed=rng.randrange(1, 2 ** 31), level=i + 1, of=n, grade="EASY", points=0, goal=15 + 6 * rng.random()) for i in range(n)]


POWER = {"fill": 3.0, "escape": 2.7, "cells": 2.3, "strings": 2.2, "swap": 2.0, "shatter": 2.0, "grow": 1.9, "spiral": 1.7, "ripple": 1.3}


def power(j):
    """how strong a satisfying scene is: kind, how much there is in the end, and its length"""
    k = j["machine"].split(":")[0]
    n = int(re.sub(r"[^0-9]", "", j["chapter"].rsplit("(", 1)[-1]) or 1)
    t = j["length"] / FPS
    return POWER[k] + (.12 * math.log10(max(1, n)) if k == "fill" else 0) + (.4 if j["shape"].startswith("look") else 0) - .05 * max(0, t - 26) - .05 * j.get("bad", 0)


def pace(good, rng):
    """second strongest scene first, strongest last, between them strong and calm in turns; never one kind twice in a row when it can be avoided"""
    if len(good) < 3:
        return good
    L = sorted(good, key=power, reverse=True)
    kind = lambda j: j["machine"].split(":")[0]                                                                       # noqa: E731
    if len(L) > 6:                                           # a weak scene is thrown out, not shown
        L = [j for j in L if power(j) > 1.0]
    last, first = L.pop(0), L.pop(0)
    out = [first]
    while L:
        ok = [j for j in L if kind(j) != kind(out[-1])] or L
        most = max(sum(kind(q) == kind(j) for q in L) for j in ok)
        ok = [j for j in ok if sum(kind(q) == kind(j) for q in L) == most]
        j = ok[0] if len(out) % 2 == 0 else rng.choice(ok)
        L.remove(j)
        out.append(j)
    if kind(out[-1]) == kind(last) and len(out) > 2:
        for i in range(len(out) - 2, 0, -1):
            a = out[:i] + out[i + 1:]
            if kind(out[i]) != kind(last) and kind(a[i - 1]) != kind(a[i] if i < len(a) else last) and kind(out[i]) != kind(a[-1]):
                out = a + [out[i]]
                break
    return out + [last]


def style(used, rng, calm):
    """the look of a whole video: ground, texture, colours, balls, side of the words. Never the same twice, and nothing of the last videos"""
    old = [u.split("|")[1:] for u in used if u.startswith("style|")]
    best = None
    for _ in range(500):
        t = (rng.choice(list(B.GROUND)), rng.choice(B.TEXTURE), rng.choice(list(pure.PALETTES)) if calm else "rainbow", rng.choice(B.FINISH), rng.choice(list(B.ACCENT)), rng.choice(("left", "right")) if calm else "left")
        if t[0] == "black" and t[1] != "plain" or list(t) in old:
            continue
        bad = sum(w * (i + 1) * (x == y) for i, o in enumerate(old[-6:]) for x, y, w in zip(t, o, (3, 1.5, 3 if calm else 0, 1, 1, .4)))
        if best is None or bad < best[0]:
            best = (bad, t)
    return dict(zip(("ground", "texture", "palette", "finish", "accent", "side"), best[1]))


def plan(minutes, seed, used, procs, log, text="", kind=None, theme=None, calm=False):
    rng = random.Random(seed)
    k, t = choose(used, rng, text, calm)
    kind, theme = kind or k, theme or t
    theme = "pure" if kind == "pure" else theme
    n = max(2, round((minutes * 60 - INTRO - OUTRO) / (21.6 if kind != "pure" else 21.4)))
    log(f"== challenge '{kind}' with {theme}: {n} levels")
    J = draft(kind, theme, n, used, rng, text) if kind != "pure" else calm_draft(n, used, rng, text)
    st = style(used, rng, kind == "pure")
    log(f"== style {st}")
    for j in J:
        j["style"] = st
    with PM.pool(procs) as ex:
        done = list(ex.map(prepare, J))
    good = []
    for j in done:
        log(f"  {'no  ' if j.get('error') else 'ok  '}{j['format']:8s}{j['machine']:14s}{j['shape']:9s}{j.get('code', '')}  {j.get('length', 0) / FPS:.1f} s  {j.get('error') or j['bad']}  (cpu {j['cpu']} s)")
        if not j.get("error"):
            good.append(j)
    if len(good) < max(1, .6 * n):
        raise RuntimeError("too few good levels")
    if kind == "arena" and len(good) > 4:                    # the final: the winners of all levels
        w = list(dict.fromkeys(q["code"] for q in good[:-1] if q["format"] in MAIN["arena"]))[:12]
        if len(w) >= 6:
            nm = quiz.names(theme)
            f = prepare(dict(good[-1], format="survive", machine=rng.choice([m for m in G.FIGHTS if m != good[-2]["machine"]]), players=w, names=[nm[c] for c in w], goal=24))
            if not f.get("error"):
                f["chapter"] = "The Final of Champions"
                good[-1] = f
    if kind == "pure":
        good = pace(good, rng)
    solved = []
    for i, j in enumerate(good):
        j.update(level=i + 1, of=len(good), solved=list(solved), name=f"level{i + 1:02d}")
        solved.append(j["code"])
    P = dict(kind=kind, theme=theme, seed=seed, levels=good, style=st)
    if kind == "pure":                                       # the scene of the thumbnail and the title: another type than in the last videos
        past = [u.split("|")[1] for u in used if u.startswith("hero|")][::-1]
        far = lambda j: past.index(j["machine"].split(":")[0]) if j["machine"].split(":")[0] in past else 99            # noqa: E731
        ok = [i for i, j in enumerate(good) if not j["machine"].startswith(("spiral", "ripple"))] or [0]
        P["hero"] = max(ok, key=lambda i: (min(far(good[i]), 3) + (1.5 if good[i]["machine"].startswith("fill") and good[i]["shape"].startswith("look") else 0), rng.random()))
    return P


# ---------------------------------------------------------------- pictures
def pipe(path, w, h, threads=2, K=1):
    return subprocess.Popen([PM.FF, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-", "-an",
                             "-c:v", "libx264", "-preset", "veryfast" if K > 1 else "medium", "-crf", "19" if K > 1 else "17", "-pix_fmt", "yuv420p", "-g", str(FPS * 2), "-threads", str(threads), path], stdin=subprocess.PIPE)


def close(*P):
    for p in P:
        if p:
            p.stdin.close()
            if p.wait():
                raise RuntimeError("ffmpeg failed")


def render(job):
    """one level -> name_silent.mp4, name_notes.npy, name.json; also name_tall.mp4 for a Short"""
    cv2.setNumThreads(2)
    j, out, K, t0 = job["job"], job["out"], job["K"], time.time()
    base = os.path.join(out, j["name"])
    s = scene(j)
    if s.code != j["code"]:
        raise RuntimeError(f"{j['name']} ({j['machine']}) is not the planned game: {s.code}, planned {j['code']}")
    b = B.Board(K).dress(j.get("style"))
    p = pipe(base + "_silent.mp4", b.W, b.H, 2, K)
    tall = B.Board(K, True, s.bound).dress(j.get("style")) if job.get("tall") else None
    q = pipe(base + "_tall.mp4", tall.W, tall.H, 2, K) if tall else None
    prev, still, worst = None, 0.0, 0.0
    for i in range(s.length):
        light = min(1.0, (i + 1) / 8, (s.length - i) / 10)
        for bd, enc in ((b, p), (tall, q)):
            if bd:
                if hasattr(s, "lens"):
                    bd.lens(*s.lens(i))
                s.draw(bd, i)
                bd.panel(s.hud(i))
                bd.fade(light)
                enc.stdin.write(bd.full.data)
        if i % 15 == 0 and i < s.shown:
            g = cv2.resize(b.img, (200, 160), interpolation=cv2.INTER_AREA).astype(np.int16)
            if prev is not None:
                still = 0.0 if (np.abs(g - prev).max(2) > 12).sum() >= 4 else still + .25
                worst = max(worst, still)
            prev = g
    close(p, q)
    N = notes.Notes(np.random.default_rng(j["seed"]))
    s.notes(N)
    y, on = N.render(s.length / FPS)
    np.save(base + "_notes.npy", y)
    f = dict(name=j["name"], frames=s.length, seconds=round(s.length / FPS, 2), key=key_of(j), title=s.chapter() if j.get("chapter") is None else j["chapter"], still=worst, notes=len(on), render_s=round(time.time() - t0),
             problems=([f"frozen for {worst} s"] if worst > 3 else []) + ([f"length {s.length / FPS:.0f} s"] if not 9 <= s.length / FPS <= 48 else []))
    with open(base + ".json", "w", encoding="utf-8") as h:
        json.dump(f, h)
    return f


def key_of(j):
    return f"c|{j['format']}|{j['machine']}|{j['shape']}|{j['theme']}|{j['code']}"


NOUN = lambda t: quiz.THEMES.get(t, ("SIMULATION", "Simulations", ""))                                               # noqa: E731
HOOKS = {
    "pure": ["WAIT FOR THE *LAST ONE*", "{n} THINGS YOU *CAN'T STOP* WATCHING", "WATCH UNTIL IT IS *FULL*"],
    "build": ["*1 BALL* BUILDS {n} HIDDEN *{noun}S*", "CAN YOU GUESS *ALL {n}?*", "{n} HIDDEN *{noun}S*"],
    "break": ["WHAT IS *BEHIND* THE WALL?", "{n} WALLS. {n} *SECRETS*", "GUESS IT *BEFORE* IT BREAKS"],
    "arena": ["*{n}* FIGHTS. 1 CHAMPION", "WHO IS THE *LAST ONE?*", "PICK YOUR *{noun}* NOW"],
    "mega": ["{n} LEVELS. *IMPOSSIBLE* END", "CAN YOU REACH *LEVEL {n}?*", "HOW FAR CAN *YOU* GET?"],
}


def intro(job):
    """three seconds: the biggest moments at high speed and one question. The answer is not shown"""
    cv2.setNumThreads(2)
    P, out, K = job["plan"], job["out"], job["K"]
    L = P["levels"]
    show = [L[-1], L[len(L) // 2]] if len(L) > 2 else [L[-1]]
    b = B.Board(K).dress(P.get("style"))
    p = pipe(os.path.join(out, "intro_silent.mp4"), b.W, b.H, 2, K)
    n, rng = int(INTRO * FPS), random.Random(P["seed"])
    N = notes.Notes(np.random.default_rng(P["seed"]))
    noun = NOUN(P["theme"])[0]
    hook = rng.choice(HOOKS[P["kind"]]).format(n=core(P), noun=noun)
    if hook.count("SS*"):
        hook = hook.replace("SS*", "S*")
    part = n // len(show)
    for a, j in enumerate(show):
        s = scene(j)
        for i in range(part):
            u = i / part
            s.draw(b, int(s.shown * (.30 + (.30 if j["format"] in QUIZ else .5) * u)))
            t = B.words(hook, 104 * K, width=570 * K, accent=B.YELLOW)
            size = 104
            while t.shape[0] > 700 * K:
                size -= 8
                t = B.words(hook, size * K, width=570 * K, accent=B.YELLOW)
            z = 1 + .12 * max(0, 1 - (a * part + i) / 14)
            t = B.zoom(t, z)
            B.put(b.full, t, (56 if b.side == "left" else 1330) * K, 540 * K - t.shape[0] / 2)
            if i < 6:
                cv2.convertScaleAbs(b.full, dst=b.full, alpha=1, beta=int(150 * (1 - i / 6)))
            p.stdin.write(b.full.data)
        for q in range(0, part, 6):
            N.hit((a * part + q) / FPS, 0, .5 + .5 * q / part, (a * part + q) / n, q % 24 == 0)
    close(p)
    y, _ = N.render(part * len(show) / FPS)
    np.save(os.path.join(out, "intro_notes.npy"), y)
    return dict(name="intro", frames=part * len(show), seconds=part * len(show) / FPS, key="intro", title="Start", problems=[])


def outro(job):
    """all pictures come back one by one, then the question for the comments"""
    P, out, K = job["plan"], job["out"], job["K"]
    b, flat = B.Board(K).dress(P.get("style")), dict(P["style"], side="left") if P.get("style") else None
    calm, tile = P["kind"] == "pure", {}
    if calm:                                                 # small pictures of all scenes: which one was the best?
        for q in P["levels"]:
            s, c = scene(q), B.Board(1).dress(flat)
            for i in range(max(0, s.best() - 3), s.best() + 1):
                s.draw(c, i)
            q["code"], a = q["name"], c.full[:, 1258 - 540:1258 + 540]
            tile[q["name"]] = np.dstack([a, np.full(a.shape[:2], 255, np.uint8)])
    face = lambda c, d: quiz.icon(c, d) if not calm else cv2.resize(tile[c], (d, d), interpolation=cv2.INTER_AREA)       # noqa: E731
    p = pipe(os.path.join(out, "outro_silent.mp4"), b.W, b.H, 2, K)
    codes = [q["code"] for q in P["levels"]]
    n, cols = len(codes), 7 if len(codes) > 10 else 5
    rows = -(-n // cols)
    N = notes.Notes(np.random.default_rng(P["seed"] + 1))
    if calm:
        cols = min(7, max(3, math.ceil(math.sqrt(n * 2.2))))
        rows = -(-n // cols)
    d = min(190 if not calm else 330, 620 / rows, 1500 / cols if calm else 999) * K
    quizzes = sum(q["format"] in QUIZ for q in P["levels"])
    top = f"ALL *{n}* DONE!" if P["kind"] != "arena" else "THE *WINNERS*"
    ask = f"How many points did you get? Max *{3 * quizzes}*" if quizzes else "Did *your* pick win? Tell me below!"
    if calm:
        top, ask = "WHICH ONE WAS *THE BEST?*", "Write the *number* in the comments!"
    F = int(OUTRO * FPS)
    for i in range(F):
        t = i / FPS
        b.clear()
        B.middle(b.full, B.words(top, 96 * K, accent=B.YELLOW), 960 * K, 120 * K)
        for k, c in enumerate(codes):
            u = (t - .25 - k * 2.2 / n) / .28
            if u <= 0:
                continue
            z = 1 + .35 * math.sin(min(1, u) * math.pi) if u < 1 else 1
            in_row = cols if k // cols < rows - 1 else n - cols * (rows - 1)
            x, y = 960 * K + (k % cols - (in_row - 1) / 2) * d * 1.15, 260 * K + (k // cols + .5) * d
            B.middle(b.full, face(c, max(8, int(d * (.8 if not calm else .98) * min(1, u) * z))), x, y)
            if calm:
                B.middle(b.full, B.words(str(k + 1), 34 * K, B.YELLOW, stroke=4 * K), x - d * .42, y - d * .36)
        if t > 2.6:
            B.middle(b.full, B.words(ask, 62 * K, accent=B.YELLOW), 960 * K, 985 * K, min(1, (t - 2.6) / .3))
        b.fade(min(1, (F - i) / 20))
        p.stdin.write(b.full.data)
    for k in range(n):
        N.hit(.3 + k * 2.2 / n, 300 * math.sin(k), .9, k / n, True)
    for k in range(4):
        N.hit(2.7 + k * .12, 0, 1, .6 + k * .1, True)
    close(p)
    y, _ = N.render(OUTRO)
    np.save(os.path.join(out, "outro_notes.npy"), y)
    return dict(name="outro", frames=F, seconds=OUTRO, key="outro", title="Your Score", problems=[])


BIG = {
    "build": [("1 BALL", "BUILDS THIS", "{NOUN}?!"), ("1 BALL", "BECOMES", "{B}!"), ("GUESS THE", "HIDDEN", "{NOUN}!")],
    "break": [("WHAT IS", "BEHIND THE", "WALL?!"), ("BREAK", "ALL BLOCKS", "GUESS IT!"), ("1 WALL", "HIDES A", "{NOUN}?!")],
    "arena": [("ONLY 1", "OF {P} WILL", "SURVIVE!"), ("PICK 1", "WHO IS THE", "WINNER?!"), ("{P} IN", "ONLY 1 GETS", "OUT!")],
    "mega": [("LEVEL 1", "IS EASY", "LEVEL {N}?!"), ("{N} LEVELS", "CAN YOU PASS", "LEVEL {N}?!"), ("CAN YOU", "BEAT ALL", "{N} LEVELS?")],
}


def star(P):
    """the level for the thumbnail"""
    rng = random.Random(P["seed"] + 3)
    kind = P["kind"]
    ok = [j for j in P["levels"] if (kind != "arena" or j["format"] == "survive") and (kind not in ("build", "break") or j["format"] in MAIN[kind]) and (kind != "mega" or j["format"] in ("build", "survive", "break"))] or P["levels"]
    nice = ["circle", "octagon", "hexagon", "egg", "heart", "square"]
    hot = ("laser", "two_lasers", "black_hole", "spinner", "star", "gears", "gap", "blade", "bomb", "colour", "ghost", "bombs")
    j = min(ok, key=lambda q: (nice.index(q["shape"]) if q["shape"] in nice else 9) + (0 if q["machine"] in hot else 2) + (4 if q["format"] == "rewind" else 0) + (9 if q["format"] == "survive" and G.ROOM[q["machine"]] in ("wide", "capsule") else 0) + rng.random() * 2)
    return j, scene(j), rng


def split(P, path):
    """1 BALL | 7,057 BALLS: the start and the end of one scene next to each other"""
    j, s, n = P["levels"][P["hero"]], None, 0
    s = scene(j)
    st = P.get("style")
    im = B.ground(st["ground"], "plain", 1280, 720, 1) if st else np.zeros((720, 1280, 3), np.uint8)
    first = next((i for i in range(s.shown) if s.count(i) >= 1), 0) + 8
    for k, i in enumerate((first, s.length - 25 if j["machine"].startswith("fill") else s.best())):
        b = B.Board(1).dress(dict(st, side="left", texture="plain") if st else None)
        for q in range(max(0, i - 6), i + 1):
            s.draw(b, q)
        h = max(-s.A.y0, s.A.y1) + 16
        w = max(s.bound + 16, h * .9)
        a = b.full[int(max(0, 540 - h)):int(min(1080, 540 + h)), int(max(610, 1258 - w)):int(min(1920, 1258 + w))]
        z = min(632 / a.shape[1], 590 / a.shape[0])
        a = cv2.resize(a, (int(a.shape[1] * z), int(a.shape[0] * z)), interpolation=cv2.INTER_AREA)
        a = np.clip(a.astype(np.float32) * 1.2 + 3, 0, 255).astype(np.uint8)
        x, y = 320 + 640 * k - a.shape[1] // 2, 124 + (596 - a.shape[0]) // 2
        im[y:y + a.shape[0], x:x + a.shape[1]] = a
    begin = pure.start(j)
    end = f"{s.total:,} {s.label}"
    size = 82                                                # both texts equally big, with air around them
    while size > 40 and max(B.words(t, size, stroke=5).shape[1] for t in (begin, end)) > 500:
        size -= 3
    B.middle(im, B.words(begin, size, stroke=5), 320, 66)
    B.middle(im, B.words(end, size, color=B.YELLOW, stroke=5), 960, 66)
    im[:, 637:643] = 255
    if P.get("badge"):
        B.badge(im, *P["badge"])
    cv2.imwrite(path, cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
    return f"{begin} | {end}"


def thumbnail(P, out, path):
    if P["kind"] == "pure":
        return split(P, path)
    j, s, rng = star(P)
    b = B.Board(1).dress(dict(P["style"], side="left") if P.get("style") else None)
    i = s.best()
    for k in range(max(0, i - 6), i + 1):
        s.draw(b, k)
    im = np.zeros((720, 1280, 3), np.uint8)
    reach = min(620, s.bound + 24)
    h = max(500, max(-s.A.y0, s.A.y1) + 24)
    z = min(352 / h, 430 / reach)
    a = b.full[int(max(0, 540 - h)):int(min(1080, 540 + h)), int(1258 - reach):int(min(1920, 1258 + reach))]
    a = cv2.resize(a, (int(a.shape[1] * z), int(a.shape[0] * z)), interpolation=cv2.INTER_AREA)
    a = np.clip(a.astype(np.float32) * 1.18 + 2, 0, 255).astype(np.uint8)
    x, y = 1268 - a.shape[1], 360 - a.shape[0] // 2
    im[max(0, y):max(0, y) + a.shape[0], x:x + a.shape[1]] = a[:720]
    return cover(P, j, s, rng, im, x - 40 if x > 380 else 420, path)


def cover(P, j, s, rng, im, w, path):
    """1280x720: three short lines on the left, the arena at its best moment on the right"""
    kind = P["kind"]
    d = dict(NOUN=quiz.THEMES[P["theme"]][0], N=len(P["levels"]), B=f"{s.total:,}" if hasattr(s, "total") else "10,000", P=len(j.get("players", [])) or 10)
    L = [q.format(**d) for q in BIG[kind][rng.randrange(3)]]
    if not j.get("players") and kind == "arena":
        L = ["PICK 1", "WHO IS THE", "WINNER?!"]
    t0, t1, t2 = B.fit(L[0], 128, w, color=B.YELLOW, stroke=6), B.fit(L[1], 78, w, stroke=5), B.fit(L[2], 128, w, color=B.RED, stroke=6)
    B.put(im, t0, 34, 70)
    if kind == "build":                                      # one ball, an arrow, the arena
        cv2.circle(im, (88, 300), 36, (255, 214, 10), -1, cv2.LINE_AA)
        cv2.circle(im, (77, 289), 10, (255, 248, 200), -1, cv2.LINE_AA)
        cv2.arrowedLine(im, (150, 300), (min(w, 400), 300), (255, 255, 255), 13, cv2.LINE_AA, tipLength=.2)
    else:
        for k, c in enumerate((j.get("players") or j.get("options") or [])[:3]):
            B.put(im, quiz.icon(c, 112), 34 + k * 128, 244)
    B.put(im, t1, 34, 412)
    B.put(im, t2, 34, 496)
    if P.get("badge"):
        B.badge(im, *P["badge"])
    cv2.imwrite(path, cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
    return " ".join(L)


TITLES = {
    "pure": ["{a} Becomes {e}! {n} Oddly Satisfying Simulations", "{n} Satisfying 2D Simulations You Can't Stop Watching ({e})", "From {a} to {e}: {n} Most Satisfying Simulations", "Watch {a} Turn Into {e} | {n} Satisfying Simulations",
             "{n} Simulations for Your Brain: {a} to {e}", "Oddly Satisfying: {a}, {e}, {n} Simulations", "{a}... Then {e}! {n} Relaxing Simulations",
             "Insane 2D Physics Simulations | {a} to {e}", "Wait Until It Is FULL! {a} Becomes {e}", "The Most Hypnotic 2D Simulations | {a} vs {e}", "Unreal! {a} Turns Into {e} | Satisfying Simulations", "You Will Watch This to the End: {a} to {e}"],
    "build": ["1 Ball Builds {n} Hidden {T}! Can You Guess Them All? ({b} Balls)", "Guess the {S} Before the Last Ball Lands! {m} Levels, {b} Balls", "Every Hit Makes 2 Balls... Until a {S} Appears! ({m} Levels)",
              "{n} Machines, 1 Ball, {n} Secret {T}: How Many Can You Guess?", "I Let 1 Ball Split Into {b} and It Built This {S}", "How Fast Can You Guess All {n} {T}? 1 Ball Builds Them"],
    "break": ["What Is Behind the Wall? Guess {n} Hidden {T}!", "Smash {n} Walls and Guess the {S} Behind Them!", "{n} Walls, {n} Secret {T}: Guess Before They Break!", "Can You Guess the {S} Before the Last Block Breaks? ({m} Levels)",
              "Breaking {n} Walls to Find Hidden {T} (Level {m} Is Insane)"],
    "arena": ["Pick Your {S}! {n} Battles, Only 1 Champion", "{n} Survival Battles: Which {S} Wins?", "Last {S} Standing Wins! {n} Arenas, 1 Champion", "Which {S} Survives All {n} Arenas? Pick Yours Now!", "{T} Fight in {n} Deadly Arenas: Who Wins?"],
    "mega": ["{m} Levels of {T}: Level {m} Is Insane!", "Can You Beat All {m} Levels? {T} Challenge", "Guess, Pick and Survive: {n} {T} Challenges in One Video", "The Ultimate {S} Challenge: {m} Levels From Easy to Impossible", "How Far Can You Get? {n} {T} Levels"],
}


def title(P, before, rng):
    n, (S, T, _) = core(P), NOUN(P["theme"])
    S = " ".join(w.capitalize() for w in S.split())
    b = max([q.get("balls", 0) for q in P["levels"]] or [0]) or 9000
    a = e = ""
    if P["kind"] == "pure":
        q = P["levels"][P["hero"]]
        a = pure.start(q).title()
        e = q["chapter"].split("(")[1].rstrip(")")
    C = [t.format(n=n, m=len(P["levels"]), S=S, T=T, b=f"{b:,}", a=a, e=e) for t in TITLES[P["kind"]]]
    rng.shuffle(C)
    for x, y in ((" a A", " an A"), (" a O", " an O"), ("a Animal", "an Animal")):
        C = [c.replace(x, y) for c in C]
    new = [c for c in C if c not in before and len(c) <= 98]
    if new:
        return new[0]
    c = min(C, key=len)
    return next(q for q in (f"{c} #{k}" for k in range(2, 999)) if q not in before)


def full(T):
    """as many search words as YouTube takes (500 letters, it counts the comma and the quotes too)"""
    out, size = [], 0
    for t in T + ["satisfying simulation", "bouncing balls", "ball physics", "simulation video", "satisfying ball video", "2d animation", "physics animation", "oddly satisfying video", "satisfying animation", "asmr simulation", "relaxing video"]:
        if t not in out and size + len(t) + 3 <= 480 and len(out) < 30:
            out.append(t)
            size += len(t) + 3
    return out


def tags(P):
    if P["kind"] == "pure":
        w = {"fill": ["bouncy ball simulation", "ball multiplying", "1 ball"], "swap": ["sorting algorithm", "color wheel"], "cells": ["cell division"], "shatter": ["glass breaking simulation"], "spiral": ["spiral simulation", "hypnotic"], "ripple": ["ripple simulation"], "grow": ["growing ball", "bouncing ball"], "strings": ["string art", "bouncing ball"], "escape": ["ball escape", "ring escape"]}
        return ["satisfying simulation", "oddly satisfying", "satisfying video", "2d simulation", "physics simulation", "relaxing video", "asmr simulation", "no talking"] + [t for k in dict.fromkeys(j["machine"].split(":")[0] for j in P["levels"]) for t in w[k]]
    S, T, _ = quiz.THEMES[P["theme"]]
    base = {"build": ["guess the picture", "1 ball", "ball splitting", "ball simulation", "satisfying build"], "break": ["guess the picture", "block breaker", "brick breaker simulation", "hidden picture"],
            "arena": ["battle simulation", "survival", "last one standing", "marble battle", "who wins"], "mega": ["levels", "guess the picture", "challenge video", "last one standing"]}[P["kind"]]
    return base + [f"guess the {S.lower()}", T.lower(), f"{S.lower()} quiz", "quiz", "challenge", "physics simulation", "satisfying video", "oddly satisfying", "simulation", "2d physics", "no talking", "how many can you guess"]


def produce(work, minutes=None, seed=None, shorts=2, watermark="", memory=None, jobs=None, log=print, res="4k", text="", kind=None, theme=None, dry=False):
    """a whole new video -> {"main", "shorts", "thumb", "meta"}. Called again with the same folder it continues where it stopped"""
    import make
    os.makedirs(work, exist_ok=True)
    K = 2 if str(res).lower() in ("4k", "2160p", "1440p") else 1
    seed = int(seed if seed is not None else random.SystemRandom().randrange(1, 2 ** 31))
    minutes = float(minutes or random.Random(seed).uniform(8.1, 9.0))
    used = PM.read_json(memory, []) if memory else []
    cores = os.cpu_count() or 2
    path = os.path.join(work, "plan.json")
    P = PM.read_json(path, None)
    if not isinstance(P, dict):
        log(f"== challenge video: seed {seed}, {minutes:.1f} min, {1920 * K}x{1080 * K} 60 fps")
        P = plan(minutes, seed, used, max(1, min(6, cores - (2 if cores > 4 else 0))), log, text, kind, theme, True)
        PM.write_json(path, P)
    L = P["levels"]
    log(f"{len(L)} levels, {(sum(j['length'] for j in L) / FPS + INTRO + OUTRO) / 60:.1f} min")
    if dry:
        return P
    stop = time.time() + 3.8 * 3600 if os.environ.get("GITHUB_ACTIONS") else None
    n = jobs or int(max(1, min(4 if K == 1 else 3, cores // 2, make.free_gb() // (2.5 if K > 1 else 1.5))))
    rng = random.Random(seed + 9)
    fit = [i for i, j in enumerate(L) if j["length"] / FPS < 58]
    want = sorted(fit, key=lambda i: (L[i]["shape"] in ("wide", "capsule", "diamond"), L[i]["format"] in ("war", "rewind"), rng.random()))[:shorts]
    done, todo = {}, []
    for i, j in enumerate(L):
        old = PM.read_json(os.path.join(work, j["name"] + ".json"), None)
        if old:
            done[j["name"]] = old
        else:
            todo.append(dict(job=j, out=work, K=K, tall=i in want))
    log(f"== drawing {len(todo)} levels, {n} at a time")
    with PM.pool(n) as ex:
        futs = {ex.submit(render, t): t["job"] for t in sorted(todo, key=lambda t: -t["job"]["length"])}
        ends = [ex.submit(intro, dict(plan=P, out=work, K=K)), ex.submit(outro, dict(plan=P, out=work, K=K))]
        for f in as_completed(futs):
            j = futs[f]
            if f.cancelled():
                continue
            if stop and time.time() > stop:
                for x in futs:
                    x.cancel()
            try:
                c = done[j["name"]] = f.result()
                log(f"  level {j['level']:2d} {j['format']} {j['machine']}: {c['seconds']} s, {c['problems'] or 'ok'} (drawn in {c['render_s']} s)")
            except Exception as e:                           # noqa: BLE001 - one bad level must not cost the whole video
                log(f"  level {j['level']} failed: {e!r}"[:300])
        ends = [e.result() for e in ends]
    bad = [j["name"] for j in L if j["name"] not in done or done[j["name"]]["problems"]]
    if len(bad) > .34 * len(L):
        raise RuntimeError(f"too many bad levels: {bad}")
    for b in bad:
        log(f"  quality check: {b} left out: {done.get(b, {}).get('problems', 'not drawn')}")
    clips = [ends[0]] + [done[j["name"]] for j in L if j["name"] not in bad] + [ends[1]]
    final = PM.join(clips, work)
    thumb = os.path.join(work, "thumbnail.png")
    words = thumbnail(dict(P, badge=("4K", FPS) if K > 1 else None), work, thumb)
    name = title(P, {u[6:] for u in used if u.startswith("title|")}, random.Random(seed))
    lufs, peak = notes.loudness(PM.FF, final)
    ch, t = [], 0.0
    for i, c in enumerate(clips):
        if i != 1:                                           # YouTube wants every chapter to be 10 s or longer: the start belongs to level 1
            ch.append(f"{make.mmss(t)} {c['title'] if i else clips[1]['title']}")
        t += c["seconds"]
    ch = ch[:-1] if len(ch) > 3 else ch
    S, T, _ = NOUN(P["theme"])
    lead = {"pure": f"{len(L)} simulations, and every one starts small: one ball, one cell, one drop. Then it grows until everything is full.",
            "build": f"It starts with ONE ball. Every time a machine touches it, it splits. Thousands of balls later a hidden {S.lower()} appears.",
            "break": f"Behind every wall hides a {S.lower()}. The balls smash the blocks, you guess what is behind them.",
            "arena": "Pick your champion before every fight. The winners meet in the final.",
            "mega": f"{len(L)} levels, every one is another challenge: guess the picture, pick the winner, survive the arena."}[P["kind"]]
    calm = P["kind"] == "pure"
    desc = (f"{lead}\n" + ("Which one was the best? Write the number in the comments!" if calm else "Guess early for 3 points. How many points did you get? Write your score in the comments!") + "\n\n" + "\n".join(ch) +
            ("\n\nEverything is made with code: moving balls, colour swaps, dividing cells, breaking glass. The sound is made with code too, and every note belongs to something you see.\n\nSubscribe for new satisfying simulations.\n\n#satisfying #oddlysatisfying #simulation #physics #2danimation #bouncingball #relaxing #asmr" if calm else
             "\n\nHow it works: every level is a real physics simulation made with code. It runs once to find where every ball ends up, then the balls get the colours of the picture."
             "\nPictures: Google Noto Emoji (Apache License 2.0), public domain flags. Sound: made with code, every note is a real touch.\n\n"
             f"Subscribe for the next challenge.\n\n#challenge #quiz #satisfying #simulation #physics #{'lastonestanding' if P['kind'] == 'arena' else 'guessthepicture'} #oddlysatisfying #{re.sub('[^a-z]', '', T.lower())}"))
    files, names = [], []
    for i in want:
        j = L[i]
        tall = os.path.join(work, j["name"] + "_tall.mp4")
        if j["name"] in bad or not os.path.isfile(tall):
            continue
        wav, o = os.path.join(work, "short.wav"), os.path.join(work, f"short_{len(files) + 1}.mp4")
        notes.master(PM.FF, np.load(os.path.join(work, j["name"] + "_notes.npy")), wav)
        subprocess.run([PM.FF, "-y", "-loglevel", "error", "-i", tall, "-i", wav, "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-shortest", "-movflags", "+faststart", o], check=True)
        files.append(o)
        names.append({"pure": "Wait for the end...", "build": f"Guess the {S.lower()} before the last ball lands!", "rewind": f"Time runs backwards: which {S.lower()} is it?", "break": "What is behind the wall?",
                      "survive": f"Pick one! Who survives {j['chapter'].split(':')[0]}?", "war": "Pick your team! Who takes the land?"}[j["format"]] + f" ({j['chapter'].split(':')[0].split(' (')[0]})")
    meta = dict(title=name, description=desc, tags=full(tags(P)), short_titles=names, thumbnail_text=words, seed=seed, chapters=ch, kind=P["kind"], theme=P["theme"])
    with open(os.path.join(work, "title.txt"), "w", encoding="utf-8") as f:
        f.write(name + "\n")
    PM.write_json(os.path.join(work, "report.json"), dict(title=name, levels=len(clips) - 2, minutes=round(t / 60, 2), lufs=lufs, true_peak_db=peak, meta=meta, clips=clips))
    if memory:
        PM.write_json(memory, used + [key_of(j) for j in L] + [f"show|{P['kind']}|{P['theme']}", f"title|{name}"] + (["style|" + "|".join(P["style"].values())] if P.get("style") else []) + ([f"hero|{L[P['hero']]['machine'].split(':')[0]}"] if "hero" in P else []))      # oldest first, never delete
    if os.environ.get("GITHUB_ACTIONS"):
        for f in os.listdir(work):
            if f.endswith(("_silent.mp4", "_tall.mp4")):
                os.remove(os.path.join(work, f))
    log(f"  video: {name}, {t / 60:.2f} min, {lufs} LUFS, peak {peak} dB, {len(files)} Shorts")
    return dict(main=final, shorts=files, thumb=thumb, meta=meta, clips=clips)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "..", "..", "out", "challenge"))
    ap.add_argument("--minutes", type=float)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--res", default="1080p")
    ap.add_argument("--kind", choices=KINDS + ("pure",))
    ap.add_argument("--theme", choices=list(quiz.THEMES))
    ap.add_argument("--shorts", type=int, default=1)
    ap.add_argument("--text", default="", help="title and description of a reference video")
    ap.add_argument("--memory")
    ap.add_argument("--jobs", type=int)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    produce(a.out, a.minutes, a.seed, a.shorts, memory=a.memory, jobs=a.jobs, res=a.res, text=a.text, kind=a.kind, theme=a.theme, dry=a.dry, log=lambda *q: print(*q, flush=True))
