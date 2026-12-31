"""The big scene library of the "lab" style: MACHINE / CHARACTER / SETTING.

  machine    one of the 102 stations, or two of them on top of each other ("funnel+spikes")
  character  solid, glass, jelly, liquid, hairy, balls, cubes, rings, pills
  setting    what changes from round to round: softness, material, shape, planet, litres, number ...
An idea = "machine/character/setting". What comes after "@" (colour, studio, rounds, slow motion) is only its dress:
a new colour or shape is never counted as a new idea.  python lab_mix.py KEY OUT_DIR [--res 720p]  makes one scene."""
import argparse
import math
import os

import numpy as np

import lab_fluid as U
import lab_hero as LH
import lab_make as M
import lab_scenes as LS
import lab_shapes as S
from lab_sim import World, prim as P

# machines that hang in the air (first floor) and machines that stand low (ground floor)
UP = ["funnel", "hoop", "grid", "cross", "rollers", "gates", "hole", "sieve", "cutter", "slot", "trapdoor", "paddle", "blade", "comb"]
LOW = ["disc", "spikes", "steps", "bowl", "belt", "pistons", "trampoline", "vortex", "sweeper", "shaker", "wave", "carousel", "pinwheel", "screw", "rods", "domino", "rockets",
       "launcher"]
UP, LOW = UP + LS.lab_new.UP3, LOW + LS.lab_new.LOW3
GRAV = ([1.62, 3.71, 9.81, 24.8], "Gravity: {planet}")
# character: {setting: (levels, label)}
SET = {
    "solid": {"softness": ([0, 25, 50, 75, 100], "Softness {k}%"), "material": (["Glass", "Steel", "Rubber", "Jelly", "Honey"], "{k}"),
              "shape": (["Ball", "Cube", "Ring", "Capsule"], "{k}"), "size": ([.16, .24, .32, .42], "Size {cm} cm"), "number": ([1, 3, 6, 12], "{k} Soft Balls"), "station": None},
    "glass": {"gravity": GRAV, "height": ([.15, .4, .8, 1.4], "Drop {k} m"), "number": ([1, 3, 6, 12], "{k} Glass Balls")},
    "jelly": {"size": ([.16, .24, .32, .42], "Jelly {cm} cm"), "gravity": GRAV, "number": ([1, 3, 6, 12], "{k} Jelly Cubes"), "weight": ([1, 10, 50, 300], "{k} kg"), "station": None},
    "liquid": {"thickness": ([0, 30, 60, 90], "Thickness {k}%"), "amount": ([5, 20, 70, 180], "{k} Liters"), "gravity": GRAV, "station": None},
    "hairy": {"hairs": ([100, 1000, 3000, 10000], "{k:,} Brushes"), "length": ([.06, .14, .24, .36], "Brush {cm1} cm"), "gravity": GRAV, "station": None},
    "balls": {"number": ([10, 100, 400, 1000], "{k:,} Balls"), "size": ([.025, .04, .065, .10], "Balls {mm2} mm"), "magnet": ([0, 20, 60, 200], "Magnet Force {k}"),
              "gravity": GRAV, "station": None},
    "cubes": {"number": ([1, 8, 27, 64], "{k} Cubes"), "gravity": GRAV, "station": None},
    "rings": {"number": ([1, 5, 15, 40], "{k} Rings")},
    "pills": {"number": ([1, 8, 25, 60], "{k} Capsules")},
}
THING = dict(solid="Soft Ball", glass="Glass Ball", jelly="Clear Jelly", liquid="Liquid Paint", hairy="Brush Ball", balls="Mirror Balls", cubes="Cubes", rings="Rings", pills="Capsules")
SOLID = dict(softness="Soft", material="5 Materials", shape="4 Shapes", size="Rubber Ball", number="Soft Balls", station="Rubber Ball")
COLOURS = ["red", "blue", "green", "purple", "teal", "orange", "pink", "yellow"]
HUE = dict(red=0, orange=25, yellow=45, green=125, teal=180, blue=220, purple=265, pink=325)
LOOKS = ["beige", "sage", "dusk", "blush", "graphite", "ocean", "apricot", "rose", "mint", "lilac", "night",
         "coral", "sky", "olive", "wine", "navy", "cocoa", "plum", "lemon", "forest", "ice"]
# things that would disappear in front of a wall of the same colour
CLASH = dict(amber=["orange", "yellow", "red"], violet=["purple", "blue"], terra=["orange", "red", "pink"], lagoon=["blue", "teal"], honeydew=["yellow", "orange"], peach=["orange"], cream=["yellow"], fog=["blue"], dusk=["blue"], sage=["green"], blush=["pink"], slate=["blue"], pine=["green", "teal"], berry=["pink", "purple"], mocha=["orange"], ocean=["blue", "teal"], apricot=["orange", "yellow"], rose=["pink", "red"], mint=["teal", "green"], lilac=["purple", "blue"], night=["purple", "blue"], graphite=["blue"],
             coral=["orange", "red", "pink"], sky=["blue", "teal"], olive=["green", "yellow"], wine=["red", "pink", "purple"], navy=["blue", "purple"], cocoa=["orange", "red"], plum=["purple", "pink", "blue"],
             lemon=["yellow", "orange"], forest=["green", "teal"], ice=["teal"])


def split(key):
    """-> machine, character, setting, dress"""
    a, _, d = key.partition("@")
    m, c, s = a.split("/")
    q = dict(colour="", look="beige", rounds=0, slow=1.0)
    for x in d.split(",") if d else []:
        if x in COLOURS:
            q["colour"] = x
        elif x in LOOKS:
            q["look"] = x
        elif x[0] == "r" and x[1:].isdigit():
            q["rounds"] = int(x[1:])
        elif x[0] == "x":
            q["slow"] = float(x[1:])
    q["colour"] = q["colour"] or COLOURS[LS.mix(a) % 8]
    return m, c, s, q


def is_mix(key):
    return key.count("/") == 2


# where the jelly stays until the steel ball lands on it (all 102 machines tried)
MEET = ["disc", "cross", "pegs", "rollers", "globe", "launcher", "belt", "shaker", "domeclimb", "stilts", "catapult", "twofunnels", "arch", "vortex",
        "cake", "drawbridge", "helix", "rake", "slicer", "steamroller", "swingrings"]


def fits(m, s):
    return m in MEET if s == "weight" else s != "station" or bool(LS.STATIONS[m.split("+")[0]]["knob"])      # of two machines the upper one changes: everything meets it


def ideas():
    """every idea of the library"""
    out = [f"{m}/{c}/{s}" for m, q in LS.STATIONS.items() for c, v in SET.items() for s in v if fits(m, s)]
    return out + [f"{a}+{b}/{c}/{s}" for a in UP for b in LOW for c, v in SET.items() for s in v if fits(a + "+" + b, s)]


def levels(key):
    m, c, s, q = split(key)
    L, lab = (LS.STATIONS[m.split("+")[0]]["levels"], LS.STATIONS[m.split("+")[0]]["label"]) if s == "station" else SET[c][s]
    n = q["rounds"]
    if n and 2 <= n < len(L):                                # fewer rounds: keep the first and the last
        L = [L[round(i * (len(L) - 1) / (n - 1))] for i in range(n)]
    return L, lab


def machine(m, knob=None):
    """-> shapes, height things fall from, reach, seconds, camera"""
    if "+" not in m:
        q = LS.STATIONS[m]
        return q["fn"](knob), q["top"], q["reach"], q["T"], dict(height=2.35, at=(0, 0, .80)) if q["top"] < 1.85 else dict(height=2.75, at=(0, 0, .98))
    a, b = m.split("+")
    dz = .62

    def up(f):
        return lambda t: (lambda r: ((r[0][0], r[0][1], r[0][2] + dz), r[1]))(f(t))
    top = []
    for p in LS.STATIONS[a]["fn"](knob):
        if p["kind"] == "cyl" and p["size"][0] <= .06 and p["mat"] in ("chrome", "steel"):
            continue                                         # legs would hang in the air
        p = dict(p)
        if p["move"]:
            p["move"] = up(p["move"])
        else:
            p["pos"] = (p["pos"][0], p["pos"][1], p["pos"][2] + dz)
        top.append(p)
    return top + LS.STATIONS[b]["fn"](None), LS.STATIONS[a]["top"] + dz, .2, 4.6, dict(height=2.7, at=(0, 0, .99))


def shape(name, r=.30):
    """-> mesh, distance of the small spheres, half height"""
    if name == "Cube":
        return S.block(r * .82, r * .82, r * .82, .035, 16), r / 5.6, r * .82
    if name == "Ring":
        return S.ring(r * .95, r * .37), r * .136, r * .37
    if name == "Capsule":
        return S.capsule(r * .60, r * .62, 34), r / 6.6, r * 1.22
    return S.ball(r, 44), r / 6.0, r


def crowd(n, d, z):
    """n places in a loose column"""
    for i in range(n):
        a, q = i * 2.4, (0 if n == 1 else d * (.55 + .25 * (i % 3)))
        yield (q * math.cos(a) + .01, q * math.sin(a), z + (i // 3) * d * 1.25 + (i % 3) * d * .3), (37 * i % 180, 71 * i % 180, 0)


def build(key, k):
    """-> world, F (liquid only), faces, picture facts, seconds, camera"""
    m, c, s, dress = split(key)
    col, slow = dress["colour"], dress["slow"]
    prims, z, reach, T, cam = machine(m, k if s == "station" else None)
    stone = ["granite", "marble"][LS.mix(m) % 2]
    prims = prims + [LH.STAND["square" if LS.mix(m, 1) % 2 else "round"](stone)]
    fps = 30 * slow
    liq = c == "liquid" or k == "Honey"
    w = World(prims, fps=fps, sub=max(12, round((24 if c in ("solid", "glass", "jelly") else 20) / slow)))
    if s == "gravity":
        w.g = k
    if s == "magnet" and k:
        w.force = LS.lab_more.magnet(k, (0, 0, z * .45))
    if liq:
        litres = k if s == "amount" else 35 if k == "Honey" else 110
        a = min(.27, max(.12, (litres / 1000 / 2.2) ** (1 / 3)))
        h, d = litres / 1000 / a / a, .024
        pts = U.block((a, a, h), d, (.005, .005, z + .1 + h / 2))
        visc = 88 if k == "Honey" else k if s == "thickness" else 45
        F = U.run(w, pts, d, visc, T, sub=max(4, round(6 / slow)), speed=(0, 0, -1.2))
        return w, F, [], dict(fluid=dict(d=d, mat="gold" if k == "Honey" else "metal:" + col)), T, cam
    f, pic = [], {}
    if c == "solid":
        if s == "number":
            r = .19 if k < 12 else .15
            for p, rot in crowd(k, 1.2 * r, z + r):
                b, sp, _ = shape("Ball", r)
                w.add_body(b["inside"], b["size"], sp * 1.1, 45, b["v"], b["n"], p, mat=col)
                f.append(b["f"])
        else:
            name = k if s == "shape" else ["Ball", "Cube", "Ring", "Capsule"][LS.mix(m, 2) % 4] if s in ("softness", "material") else "Ball"
            b, sp, h = shape(name, k if s == "size" else .30)
            soft = k if s == "softness" else dict(Glass=0, Steel=-1, Rubber=30, Jelly=78)[k] if s == "material" else 45
            rot = (14, 8, 0) if name != "Ball" else (0, 0, 0)
            at = (.02, .01, z + h)
            if soft == -1:
                w.add_body(b["inside"], b["size"], sp, 0, b["v"], b["n"], at, rot, weight=3.0, mat="chrome")
                f.append(b["f"])
            else:
                f = LH.soft_or_glass(w, b, sp, soft, at, "jelly:" + col if k in ("Jelly", "Glass") else col, rot=rot)
    elif c == "glass":
        n = k if s == "number" else 1
        r = .30 if n == 1 else .17
        z = z if s != "height" else max(.5, z - .9) + k
        for p, rot in crowd(n, 1.25 * r, z + r):
            b, sp, _ = shape("Ball", r)
            f += LH.soft_or_glass(w, b, sp * (1 if n == 1 else 1.25), 0, p, "jelly:" + col, breaks=2.9 if s != "number" else 2.0, pieces=90 if n == 1 else max(14, 60 // n))
    elif c == "jelly":
        r = k if s == "size" else .28 if s != "number" or k == 1 else .17 if k < 12 else .14
        b, sp, h = shape("Cube", r * 1.1)
        if s == "number" and k > 1:
            for p, rot in crowd(k, 1.45 * r, z + h):
                w.add_body(b["inside"], b["size"], sp * 1.1, 60, b["v"], b["n"], p, rot, mat="jelly:" + col)
                f.append(b["f"])
        else:
            f = LH.soft_or_glass(w, b, sp, 66, (.02, .01, z + h), "jelly:" + col, rot=(10, 6, 20) if s != "weight" else (0, 0, 20))
        if s == "weight":                                    # a steel ball follows; it gets heavier and bigger every round
            q = {1: .085, 10: .12, 50: .16, 300: .21}[k]
            o = S.ball(q, 36)
            w.add_body(o["inside"], o["size"], q / 3.6, 0, o["v"], o["n"], (.02, .01, z + 2 * h + q + .75), weight={1: .5, 10: 2, 50: 6, 300: 16}[k], mat="chrome")
            f.append(o["f"])
    elif c == "hairy":
        n = k if s == "hairs" else 1500
        cap = LS.mix(m, 3) % 2
        b = S.capsule(.15, .16, 34) if cap else S.ball(.22, 40)
        i = w.add_body(b["inside"], b["size"], .055 if cap else .07, 0, b["v"], b["n"], (.02, .01, z + .45), (0, 20 * cap, 0), mat=col)
        Q, N = S.spots(b, n)
        L = k if s == "length" else .22
        w.add_hair(i, Q, N, L, stiff=.11, back=.016 * L / .22)
        f, pic = [b["f"]], dict(hair=dict(r=.0065 if n <= 100 else .0042 if n <= 1500 else .003, mat="hair:" + col))
    elif c == "balls":
        n, r = k if s == "number" else 350, k if s == "size" else .038
        n = max(12, min(700, int(300 * (.038 / r) ** 3))) if s == "size" else n
        LS.balls(w, z - .1, reach, n, r, .35)
        pic = dict(balls=dict(r=r, mats=["metal:" + col]))
    elif c == "cubes":
        f = LS.cubes(w, z - .1, k if s == "number" else 27, .09 if s != "number" or k < 60 else .075, "gold" if col in ("yellow", "orange") else col)
    else:
        small = S.ring(.125, .042, 36) if c == "rings" else S.capsule(.062, .075, 22)
        for p, rot in crowd(k, .19, z + .1):
            w.add_body(small["inside"], small["size"], .0185 if c == "rings" else .026, 0, small["v"], small["n"], p, rot, weight=.4, mat="gold" if col == "yellow" else col)
            f.append(small["f"])
    return w, None, f, pic, T, cam


def play(key, k, stem):
    """physics of one round -> stem.npz + stem.json and the facts for sound and picture"""
    look, slow = split(key)[3]["look"], split(key)[3]["slow"]
    w, F, faces, pic, T, cam = build(key, k)
    if F is None:
        F = w.run(T, watch=LS.calm)
    return dict(LH.pack(w, F, faces, pic, stem, cam, look, slow), weight=split(key)[2] == "weight")


def spikes(D):
    """for how many pictures is a skin caught somewhere and pulled into long spikes? (good jelly stays below 6.5 times its length)"""
    worst = 0
    for a in D.files:
        if a.startswith("skin") and D["face" + a[4:]].ndim == 2:
            F, x = D["face" + a[4:]].astype(int), D[a][::3].astype(np.float32) / 8000
            e = np.stack([F[:, :-1].ravel(), F[:, 1:].ravel()], 1)
            e = e[(e >= 0).all(1) & (e[:, 0] != e[:, 1])]
            if len(e) < 50:
                continue
            l = np.linalg.norm(x[:, e[:, 0]] - x[:, e[:, 1]], axis=2)
            m = np.median(l[0])
            if m > 1e-6:
                worst = max(worst, 3 * int(((l / np.maximum(l[0], m * .5) > 7).sum(1) >= 4).sum()))
    return worst


def meets(D):
    """steel ball on jelly: for how many pictures do they touch, in view?"""
    x, b = D["skin0"].astype(np.float32) / 8000, D["skin1"].astype(np.float32) / 8000
    c = b.mean(1)
    r = np.linalg.norm(b[0] - c[0], axis=1).max()
    d = np.linalg.norm(x - c[:, None], axis=2)
    return int((((d < r * 1.12).sum(1) >= 3) & (np.abs(c[:, 0]) < 1.2) & (c[:, 2] > .1)).sum())


def judge(R, stems):
    """is it worth watching? every round is in view, something is touched, and the rounds end in different ways.
    -> (reason or "", how different the rounds are)"""
    P = []
    for r, stem in zip(R, stems):
        with np.load(stem + ".npz", allow_pickle=False) as D:
            if spikes(D) >= 12:
                return "the skin is pulled into spikes", 0
            if r.get("weight") and meets(D) < 15:
                return "the steel ball misses the jelly", 0
            q = [D[a].reshape(r["frames"], -1, 3)[:, ::7].astype(np.float32) / 8000 for a in D.files if a in ("balls", "hair", "fluid") or a.startswith("skin")]
        x = np.concatenate(q, 1)
        away = x[..., 2] < -3.5                              # pieces before the break, the whole after it
        x = np.where(away[..., None], np.nan, x)
        seen = (x[..., 2] > -.3) & (np.abs(x[..., 0]) < 1.9) & (x[..., 2] < 2.8)
        if not np.isfinite(x[seen]).all() or r["frames"] < 24:
            return "broken numbers", 0
        share = seen.sum(1) / np.maximum(1, (~away).sum(1))
        if (share > .12).sum() < 36:
            return "out of view too soon", 0
        z = np.where(seen, x[..., 2], np.nan)
        wide = np.where(seen, np.hypot(x[..., 0], x[..., 1]), np.nan)
        with np.errstate(all="ignore"):
            import warnings
            warnings.simplefilter("ignore")
            p = np.stack([np.nan_to_num(np.nanmean(z, 1)), np.nan_to_num(np.nanstd(z, 1)) * 1.5, np.nan_to_num(np.nanmean(wide, 1)), share], 1)
        n = 100
        P.append(np.vstack([p, np.repeat(p[-1:], max(0, n - len(p)), 0)])[:n])
    if sum(len(r["events"]) > 0 for r in R) < len(R) - 1:
        return "nothing is touched", 0
    d = [float(np.abs(a[15:] - b[15:]).mean(0).sum()) for a, b in zip(P, P[1:])]
    e = float(np.abs(P[0][15:] - P[-1][15:]).mean(0).sum())
    look = {"Glass", "Ball"} & {str(r.get("level")) for r in R}     # other materials and shapes are different to look at
    if e < (.25 if look else .22) or sorted(d)[len(d) // 2] < .07:
        return f"the rounds look alike ({e:.2f}, {min(d):.2f})", e
    return "", e


def name(key):
    m, c, s, q = split(key)
    who = {"softness": "Glass to Jelly", "material": "5 Materials", "shape": "4 Shapes", "number": "Soft Balls"}.get(s, "Rubber Ball") if c == "solid" else \
        ("Steel Ball and Jelly" if s == "weight" else "Clear Jelly") if c == "jelly" else {"thickness": "Thin to Thick Paint", "amount": "Liters of Paint", "gravity": "Moon Paint"}.get(s, "Liquid Paint") if c == "liquid" else THING[c]
    W = [LS.STATIONS[x]["words"] for x in m.split("+")]
    return f"{who} vs {W[0]}" + (f" and {W[1]}" if len(W) > 1 else "")


# ---------------------------------------------------------------- formats: how a whole video is built
KIND = {"liquid": ["liquid/thickness", "liquid/amount", "liquid/gravity"], "hair": ["hairy/hairs", "hairy/length", "hairy/gravity"], "magnet": ["balls/magnet"], "soft": ["solid/softness", "jelly/size", "jelly/number"], "weight": ["jelly/weight"],
        "cubes": ["cubes/number", "cubes/gravity"], "balls": ["balls/number", "rings/number", "pills/number", "solid/number", "jelly/number"],
        "speed": [c + "/station" for c in ("solid", "jelly", "liquid", "hairy", "balls", "cubes")], "gravity": [c + "/gravity" for c in ("glass", "jelly", "balls", "liquid", "hairy", "cubes")],
        "size": ["solid/size", "balls/size", "glass/height"], "material": ["solid/material"], "shape": ["solid/shape"], "glass": ["glass/number", "glass/height", "glass/gravity", "solid/softness"]}
# name: (kinds and how often, title, first words of the description)
FORMATS = {
    "mix": (dict(liquid=3, soft=3, glass=2, balls=2, hair=2, speed=3, magnet=1, weight=1, material=1, cubes=1, size=1, gravity=1, shape=1), "3D Physics Simulations", "One setting changes in every round."),
    "materials": (dict(material=4, soft=3, shape=3, liquid=3, glass=2, cubes=1), "Material Tests in 3D: Glass vs Steel vs Rubber vs Jelly", "The same machine meets glass, steel, rubber, jelly and honey."),
    "numbers": (dict(balls=5, cubes=2, glass=3, liquid=3, hair=3), "Number Simulations in 3D: 1 vs 1,000", "Every round has more of the same thing."),
    "liquids": (dict(liquid=9, soft=3, glass=2, balls=2), "Liquid Simulations in 3D: Water to Honey", "Paint, water and honey run through the strangest machines."),
    "breaking": (dict(glass=7, soft=4, material=3, speed=2), "Breaking Simulations in 3D: Glass to Jelly", "What breaks, what bends and what bounces back?"),
    "speed": (dict(speed=10, glass=2, liquid=2, magnet=2), "Machine Simulations in 3D: Slow to Fast", "The machines get faster in every round."),
    "planets": (dict(gravity=8, glass=2, liquid=2, size=2, soft=2), "Gravity Simulations in 3D: Moon to Jupiter", "The same drop on the Moon, Mars, Earth and Jupiter."),
    "sizes": (dict(size=6, weight=1, liquid=3, hair=3, soft=2, shape=1), "Size Simulations in 3D: Small to Giant", "The same thing gets bigger in every round."),
}


def kinds_of(fmt, n, rng):
    """n kinds in playing order, as different as possible from one to the next"""
    q = FORMATS[fmt][0]
    pool = [k for k, v in q.items() for _ in range(max(1, round(v * n / sum(q.values()))))]
    while len(pool) < n:
        pool.append(rng.choice(list(q)))
    rng.shuffle(pool)
    pool.sort(key=lambda k: pool.index(k) if False else 0)
    out = []
    left = pool[:]
    while left and len(out) < n:
        c = [k for k in left if not out or k != out[-1]] or left
        k = max(c, key=lambda x: (left.count(x), rng.random()))
        left.remove(k)
        out.append(k)
    for i, k in enumerate(out):                              # the first scene decides if people stay: a strong one
        if k in ("liquid", "material", "soft", "glass"):
            out.insert(0, out.pop(i))
            break
    return out


def _free(kind, used, taken, prev, rng):
    C = []
    for cs in [x for x in KIND[kind] if x not in taken] or KIND[kind]:      # a setting that is not in this video yet, if there is one
        if prev and prev.split("/", 1)[1] == cs and len(KIND[kind]) > 1:
            continue
        s = cs.split("/")[1]
        M_ = [m for m in LS.STATIONS if fits(m, s)]
        if s != "weight":
            M_ += [f"{a}+{b}" for a in UP if a not in taken for b in LOW if b not in taken and rng.random() < .3]
        C += [x for x in (f"{m}/{cs}" for m in M_) if x not in used and x.split("/")[0] not in taken]
    return C


def pick(kind, used, taken, prev, rng):
    """an unused idea of this kind; every machine (also as a part of two) appears once in a video.
    A kind that is used up (few machines suit the steel ball) gives its place to a kind that is not"""
    C = _free(kind, used, taken, prev, rng)
    if not C:
        have = {x for x in taken if "/" in x}
        rest = [k for k in KIND if k != kind]
        rng.shuffle(rest)
        for k in sorted(rest, key=lambda k: sum(x in have for x in KIND[k]) / len(KIND[k])):      # first what this video has least of
            C = _free(k, used, taken, prev, rng)
            if C:
                break
    if not C:
        raise RuntimeError("no unused idea left for " + kind)
    return rng.choice(C)


_levels, _play, _words = LS.levels, M.play, LS.words
LS.levels = lambda key: levels(key) if is_mix(key) else _levels(key)
LS.words = lambda lab, k: lab.format(k=k) if isinstance(k, str) else _words(lab, k)
M.play = lambda key, k, stem: (play if is_mix(key) else _play)(key, k, stem)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("key")
    ap.add_argument("out")
    ap.add_argument("--res", default="720p")
    a = ap.parse_args()
    M.make(a.key, a.out, a.key.split("@")[0].replace("/", "_"), a.res, 12, rounds=list(range(len(LS.levels(a.key)[0]))), log=lambda m: print(m, flush=True))
