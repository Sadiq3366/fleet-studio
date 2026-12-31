"""Strong scenes: one machine, one character, every round ends in a clearly different way. Makes the same files as lab_make.
  python lab_hero.py NAME OUT_DIR [--res 720p]"""
import argparse
import json
import math

import numpy as np

import lab_fluid as U
import lab_make as M
import lab_scenes as LS
import lab_shapes as S
from lab_sim import World, prim as P

STAND = dict(round=lambda m: P("cyl", (.8, 1.0, .05), (0, 0, -1.0), mat=m), square=lambda m: P("box", (.75, .75, 1.0, .05), (0, 0, -1.0), (0, 0, 45), m))


def pit(m, r=.3):
    """a square stand with a deep round hole: the goal of a scene"""
    return P("holed", (.75, .75, 1.0, .05, r), (0, 0, -1.0), (0, 0, 45), m)


def soft_or_glass(w, sh, sp, k, pos, c, rot=(0, 0, 0), breaks=2.0, pieces=90, centre=None, weight=1.0):
    """the character of a scene: softness 0 = brittle, it bursts; 1..100 = softer and softer"""
    if k:
        w.add_body(sh["inside"], sh["size"], sp, k, sh["v"], sh["n"], pos, rot, weight=weight, mat=c)
        return [sh["f"]]
    _, g = w.add_shards(sh, sp * .94, pieces, pos, rot, weight=weight, breaks=breaks, centre=centre, mat=c)
    return [sh["f"], g]


def ended(t0):
    return lambda w, t: t > t0 and LS.calm(w, t)


def liquid(prims, k, c, size, at, d=.024, T=3.0, speed=-1.6):
    F = U.run(World(prims), U.block(size, d, at), d, k, T if k else T * .7, speed=(0, 0, speed))
    return World(prims), F, [], dict(fluid=dict(d=d, mat="metal:" + c if c != "gold" else "gold"))


def paint_globe(k, c):
    """a long pour of mirror paint on a marble globe: splash, skirt, full coat"""
    return liquid([P("sphere", (.34,), (0, 0, .95), mat="marble", mu=.25), P("cyl", (.035, .35, .005), (0, 0, .33), mat="chrome"), STAND["round"]("granite")],
                  k, c, (.30, .30, 2.3), (0, 0, 2.62))


def paint_funnel(k, c):
    """liquid through a glass funnel into the hole: rushes through, hangs, blocks it"""
    return liquid([P("funnel", (.12, .50, .27, .018), (0, 0, .98), mat="glass", mu=.1), pit("marble", .26)], k, c, (.5, .5, .75), (0, 0, 1.95), T=3.6, speed=-.8)


def paint_steps(k, c):
    """liquid down three round marble steps"""
    return liquid([P("cyl", (r, .11, .02), (0, 0, z), mat="marble", mu=.3) for r, z in ((.24, .55), (.42, .33), (.60, .11))] + [STAND["square"]("granite")],
                  k, c, (.26, .26, 2.4), (0, 0, 2.2), T=3.2)


def hammer_pillar(k, c):
    """a steel hammer against a candy pillar: bursts, bends, wraps around the hammer"""
    w = World(LS.STATIONS["hammer"]["fn"](None) + [STAND["round"]("granite")], sub=24)
    f = soft_or_glass(w, S.capsule(.17, .32, 36), .042, k, (0, 0, 1.1), c, centre=(-.15, 0, .1))
    return w, w.run(3.2, watch=ended(2.2)), f, {}


def rollers_pit(k, c):
    """two marble rollers pull the ball in: it bursts, gets stuck, or is squeezed through into the hole"""
    w = World([LS.log(.25, .45, (s * .37, 0, .78), rpm=s * 45, mu=.9) for s in (-1, 1)] + [pit("granite", .33)], sub=24)
    f = soft_or_glass(w, S.ball(.31, 44), .052, k, (0, 0, 1.75), c)
    return w, w.run(4.0, watch=ended(2.4)), f, {}


def press_ring(k, c):
    """a steel press on a candy ring that lies on a marble plate"""
    w = World(LS.STATIONS["press"]["fn"](.9) + [STAND["square"]("marble")], sub=24)
    f = soft_or_glass(w, S.ring(.29, .125), .045, k, (0, 0, .226 if not k else .25), c, breaks=.75, pieces=110)
    return w, w.run(3.4), f, {}


def ring_cone(k, c):
    """a ring falls over a marble globe: bursts, bounces off, slides down like a wet sock"""
    w = World([P("sphere", (.33,), (0, 0, .72), mat="marble", mu=.2), P("cyl", (.05, .22, .01), (0, 0, .2), mat="chrome"), STAND["round"]("granite")], sub=24)
    f = soft_or_glass(w, S.ring(.27, .10), .038, k, (.02, 0, 1.75), c, rot=(12, 0, 0))
    return w, w.run(3.4, watch=ended(2.0)), f, {}


def spike_drop(k, c):
    """a ball falls on steel cones"""
    w = World(LS.STATIONS["spikes"]["fn"](.12) + [STAND["round"]("marble")], sub=24)
    f = soft_or_glass(w, S.ball(.33, 44), .052, k, (.01, 0, 1.6), c, pieces=120)
    return w, w.run(3.2, watch=ended(2.0)), f, {}


def jelly_shot(k, c):
    """a heavy steel ball falls on a clear block: it bursts, throws the ball back, swallows it"""
    w = World([STAND["square"]("marble")], sub=24)
    f = soft_or_glass(w, S.block(.36, .36, .24, .03, 16), .055, k * .72, (0, 0, .25), "jelly:" + c, rot=(0, 0, 20), breaks=2.5, pieces=130, centre=(0, 0, .2))
    b = S.ball(.17, 40)
    w.add_body(b["inside"], b["size"], .045, 0, b["v"], b["n"], (.01, .01, 1.85), weight=4.0, mat="chrome")
    return w, w.run(3.2, watch=ended(2.0)), f + [b["f"]], {}


def hair_ring(k, c):
    """a hairy capsule through a gold ring into the hole: the more hair, the harder it gets"""
    w = World([P("ring", (.35, .045), (0, 0, .95), mat="gold", mu=.4)] + LS.lab_more.posts(.40, .93, 4, .02) + [pit("marble", .34)], sub=20)
    b = S.capsule(.17, .20, 36)
    i = w.add_body(b["inside"], b["size"], .055, 0, b["v"], b["n"], (0, 0, 1.75), mat=c)
    Q, N = S.spots(b, k)
    w.add_hair(i, Q, N, .24, stiff=.10, back=.022)
    return w, w.run(3.4, watch=ended(2.0)), [b["f"]], dict(hair=dict(r=.0065 if k <= 100 else .0042 if k <= 1000 else .003, mat="hair:" + c))


def magnet_lift(k, c):
    """a steel ball comes down to a cube of magnet balls and goes up again: it takes nothing, a beard, everything"""
    z = lambda t: 1.0 if 1.3 < t < 1.7 else 1.0 + 2.2 * max(0, 1 - t / 1.3) ** 1.5 if t <= 1.3 else 1.0 + .75 * min(1.0, (t - 1.7) / 1.1)     # noqa: E731
    w = World([P("sphere", (.17,), (0, 0, 2.4), mat="chrome", mu=.9, move=lambda t: ((0, 0, z(t)), (0, 0, 0))),
               P("cyl", (.022, .9, .005), (0, 0, 3), mat="steel", move=lambda t: ((0, 0, z(t) + 1.05), (0, 0, 0))), STAND["square"]("granite")], sub=20)
    n, r = 7, .043
    g = (np.arange(n) - (n - 1) / 2) * 2.02 * r
    w.add_balls(np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3) + (0, 0, -g[0] + r + .002), r, bounce=.1)

    def pull(w, t, dt):
        d = np.array([0, 0, z(t)]) - w.x
        q = (d * d).sum(1)
        w.v += d / np.sqrt(q)[:, None] * np.minimum(140.0, .011 * k / (q + .01))[:, None] * dt
        w.v *= 1 - min(.5, (6 if k > 20 else 0) * dt * 1.0) * (q < .16)[:, None]
    return w, w.run(3.6, pull if k else None), [], dict(balls=dict(r=r, mats=["metal:" + c]))


def wreck_cubes(k, c):
    """the same big cube made of 1, 8, 64, 216 cubes, hit by a marble wrecking ball"""
    def rod(t, d):
        a = math.radians(70 * math.cos(3.1 * max(0, t - .5)))
        return (-math.sin(a) * d, 0, 2.55 - math.cos(a) * d), (0, math.degrees(a), 0)
    w = World([P("sphere", (.23,), (0, 0, 9), mat="marble", mu=.3, move=lambda t: rod(t, 2.05)),
               P("cyl", (.018, .95, .004), (0, 0, 9), mat="chrome", move=lambda t: rod(t, .95)), STAND["square"]("granite")], sub=20)
    m = round(k ** (1 / 3))
    h = .32 / m
    b, f = S.block(h * .985, h * .985, h * .985, min(.03, h * .16), 6), []
    for i in range(k):
        q = np.array([i % m, i // m % m, i // m // m]) - np.array([(m - 1) / 2, (m - 1) / 2, 0])
        w.add_body(b["inside"], b["size"], h * (.58 if m > 1 else .3), 0, b["v"], b["n"], (q[0] * 2 * h, q[1] * 2 * h, h + .002 + q[2] * 2 * h), weight=.3 * h / .09, mat=c)
        f.append(b["f"])
    return w, w.run(3.2, watch=ended(2.3)), f, {}


SOFT, VISC, HAIR = ([0, 25, 50, 75, 100], "Softness {k}%"), ([0, 30, 60, 90], "Thickness {k}%"), ([10, 100, 1000, 10000], "{k:,} Brushes")
SCENES = {"hammer_pillar": (hammer_pillar, *SOFT, "blue"), "rollers_pit": (rollers_pit, *SOFT, "orange"), "press_ring": (press_ring, *SOFT, "red"),
          "ring_cone": (ring_cone, *SOFT, "purple"), "spike_drop": (spike_drop, *SOFT, "gold"), "jelly_shot": (jelly_shot, *SOFT, "teal"),
          "paint_globe": (paint_globe, *VISC, "pink"), "paint_funnel": (paint_funnel, *VISC, "green"), "paint_steps": (paint_steps, *VISC, "gold"),
          "hair_ring": (hair_ring, *HAIR, "teal"), "magnet_lift": (magnet_lift, [100, 300, 500, 800], "Magnet Force {k}", "blue"),
          "wreck_cubes": (wreck_cubes, [1, 8, 64, 216], "{k} Cubes", "gold")}


NAMES = dict(hammer_pillar="Steel Hammer vs Candy Pillar", rollers_pit="Candy Ball vs Two Rollers", press_ring="Steel Press vs Candy Ring", ring_cone="Ring vs Marble Globe",
             spike_drop="Golden Ball vs Sharp Cones", jelly_shot="Steel Ball vs Clear Jelly", paint_globe="Liquid Paint vs Marble Globe", paint_funnel="Thick Liquid vs Glass Funnel",
             paint_steps="Liquid Gold vs Marble Steps", hair_ring="Hairy Capsule vs Gold Ring", magnet_lift="Magnet vs 343 Steel Balls", wreck_cubes="Wrecking Ball vs Golden Cube")
_levels, _play = LS.levels, M.play


def levels(key):
    return SCENES[key][1:3] if key in SCENES else _levels(key)


def any_play(key, k, stem):
    return (play if key in SCENES else _play)(key, k, stem)


LS.levels, M.play = levels, any_play                         # every maker (clip, full video, thumbnail) knows these scenes


def play(name, k, stem):
    w, F, faces, pic = SCENES[name][0](k, SCENES[name][3])
    return pack(w, F, faces, pic, stem, dict(height=2.35, at=(0, 0, .80)))


def still_from(X, n, lim=.015):
    """the picture after which nothing in view moves any more (a little time to look at the end is added)"""
    X = [x[:, ::max(1, x.shape[1] // 1500)] for x in X]
    go = [True] * 8
    for f in range(8, n):                                    # the way over 8 pictures: drops that only tremble do not count
        a = np.concatenate([x[f - 8] for x in X])
        b = np.concatenate([x[f] for x in X])
        view = (b[:, 2] > -.35) & (np.abs(b[:, 0]) < 1.9)
        way = np.linalg.norm(b - a, axis=1)[view]            # a few splinters that tremble on the spot do not count either
        go.append(view.any() and np.mean(way > .010) > lim and way.mean() > .002)
    go = np.nonzero(go)[0]
    return min(n, max(46, int(go[-1]) + 8))


def _quiet(X, n):
    """nearly nothing moves in the last pictures"""
    a, b = [np.concatenate([x[f][::7] for x in X]) for f in (max(0, n - 6), n - 1)]
    view = (b[:, 2] > -.35) & (np.abs(b[:, 0]) < 1.9)
    return not view.any() or float(np.mean(np.linalg.norm(b - a, axis=1)[view])) < .012


def pack(w, F, faces, pic, stem, cam, look="beige", slow=1.0, light="soft", hold=0):
    """save one played round for Blender -> the facts for sound and picture. The end of a round with an empty stage is cut.
    hold = so many pictures more of the result when everything has come to rest"""
    n = F["frames"]
    X = [np.asarray(F[a]).reshape(n, -1, 3) for a in ("balls", "hair", "fluid", "manyp") if a in F and len(F[a])] + [s.reshape(n, -1, 3) for s in F["skins"]]
    seen = np.array([np.mean(np.concatenate([(x[f, ::5, 2] > -.35) & (np.abs(x[f, ::5, 0]) < 1.9) for x in X])) for f in range(n)])
    busy = np.nonzero(seen > .04 * max(.05, seen.max()))[0]
    n = min(n, max(66, int(busy[-1]) + 22 if len(busy) else n))
    whole = n
    n = still_from(X, n, .04 if "fluid" in F and len(F["fluid"]) else .015)
    n = min(whole, max(n, int(30 * slow * pic.get("until", 0))))           # a solid shape still moves although the rest is quiet
    d = dict(pos=F["pos"][:n], rot=F["rot"][:n])
    for a in ("balls", "hair", "fluid"):
        if a in F and len(F[a]):
            d[a] = F[a][:n]
    for i, s in enumerate(F["skins"]):
        far = np.median(np.abs(s[:n]).max(2), 1) > 3.7      # thrown far away: gone, never pressed flat at the edge of the stored space
        d[f"skin{i}"] = np.where(far[:, None, None], np.float32([0, 0, -3.95]), s[:n]) if far.any() else s[:n]
        d[f"face{i}"] = np.array([tuple(t) + (-1,) * (4 - len(t)) for t in faces[i]], np.int32)
    if w.many:
        d["manyp"], d["manyq"], d["facemv"] = np.asarray(F["manyp"])[:n], np.asarray(F["manyq"])[:n], w.many["v"].astype(np.float32)
        d["facemf"] = np.array([tuple(t) + (-1,) * (4 - len(t)) for t in w.many["f"]], np.int32)
    rest = hold if n < whole or F["frames"] < 12 or _quiet(X, n) else 0
    if rest:
        d = {a: b if a.startswith("face") else np.concatenate([b, np.repeat(b[-1:], rest, 0)]) for a, b in d.items()}
    if getattr(w, "lawn", None) is not None:
        d["facelawn"] = w.lawn.astype(np.float32)
    np.savez_compressed(stem + ".npz", **{a: np.round(np.clip(np.nan_to_num(b), -4, 4) * 8000).astype(np.int16) if a in ("balls", "hair", "fluid", "manyp") or a.startswith("skin") else b
                                          for a, b in d.items()})
    with open(stem + ".json", "w", encoding="utf-8") as f:
        json.dump(dict(prims=[{a: q[a] for a in ("kind", "size", "mat", "look")} for q in w.prims], bodies=[dict(mat=b["mat"]) for b in w.skins],
                       balls=pic.get("balls"), hair=pic.get("hair"), fluid=pic.get("fluid"), cam=cam, look=look, light=light, many=dict(mats=w.many["mats"]) if w.many else None), f)
    soft, rub, E = [b["soft"] for b in w.bodies], list(F["rub"]), np.array(F["events"], float).reshape(-1, 7)
    if "fluid" in d:                                         # wet: low soft pats and a rustle as strong as the flow
        soft, rub = [60], np.cumsum(F["flow"]) * .12
        if len(E):
            E[:, 6] = 0
    E[:, 0] *= slow                                          # slow motion: the film runs longer than the physics
    E = E[E[:, 0] < n / 30 - .02]
    rub = list(rub[:n]) + [rub[n - 1]] * rest if len(rub) else rub
    n += rest
    S_, same = [d[x].reshape(n, -1) for x in d if not x.startswith("face")], [0]
    for f in range(1, n):
        g = same[-1]
        same.append(g if all(np.abs(a[f] - a[g]).max() < 4e-4 for a in S_) else f)
    return dict(frames=n, same=same, events=E, rub=rub[:n], mats=[q["mat"] for q in w.prims], soft=soft, balls=bool(w.balls),
                small=len(w.bodies) > 4 or bool(w.many), deep=0.0, calm=0.0, acts="until" in pic)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=SCENES)
    ap.add_argument("out")
    ap.add_argument("--res", default="720p")
    ap.add_argument("--samples", type=int, default=12)
    a = ap.parse_args()
    q = SCENES[a.name]
    M.make(a.name, a.out, a.name, a.res, a.samples, rounds=list(range(len(q[1]))), log=lambda m: print(m, flush=True))
