"""Strong scenes: one machine, one character, every round ends in a clearly different way. Makes the same files as lab_make.
  python lab_hero.py NAME OUT_DIR [--res 720p]"""
import argparse
import json

import numpy as np

import lab_fluid as U
import lab_make as M
import lab_scenes as LS
import lab_shapes as S
from lab_sim import World, prim as P

STAND = dict(round=lambda m: P("cyl", (.8, 1.0, .05), (0, 0, -1.0), mat=m), square=lambda m: P("box", (.75, .75, 1.0, .05), (0, 0, -1.0), (0, 0, 45), m))


def paint_globe(k):
    """a long pour of mirror paint on a marble globe: splash, skirt, full coat"""
    prims = [P("sphere", (.34,), (0, 0, .95), mat="marble", mu=.25), P("cyl", (.035, .35, .005), (0, 0, .33), mat="chrome"), STAND["round"]("granite")]
    d = .024
    F = U.run(World(prims), U.block((.30, .30, 2.3), d, (0, 0, 2.62)), d, k, 3.0 if k else 2.0, speed=(0, 0, -1.6))
    return World(prims), F, [], dict(fluid=dict(d=d, mat="metal:pink"))


def hammer_pillar(k):
    """a steel hammer against a candy pillar: bursts, bends, wraps around the hammer"""
    w = World(LS.STATIONS["hammer"]["fn"](None) + [STAND["round"]("granite")], sub=24)
    sh = S.capsule(.17, .32, 36)
    if k:
        w.add_body(sh["inside"], sh["size"], .042, k, sh["v"], sh["n"], (0, 0, 1.1), mat="blue")
        faces = [sh["f"]]
    else:
        _, g = w.add_shards(sh, .04, 90, (0, 0, 1.1), centre=(-.15, 0, .1), mat="blue")
        faces = [sh["f"], g]
    return w, w.run(3.2, watch=lambda w, t: t > 2.2 and LS.calm(w, t)), faces, {}


SCENES = {"paint_globe": (paint_globe, [0, 30, 60, 90], "Thickness {k}%"), "hammer_pillar": (hammer_pillar, [0, 25, 50, 75, 100], "Softness {k}%")}


def play(name, k, stem):
    w, F, faces, pic = SCENES[name][0](k)
    d = dict(pos=F["pos"], rot=F["rot"])
    for n in ("balls", "hair", "fluid"):
        if n in F and len(F[n]):
            d[n] = F[n]
    for i, s in enumerate(F["skins"]):
        d[f"skin{i}"] = s
        d[f"face{i}"] = np.array([tuple(t) + (-1,) * (4 - len(t)) for t in faces[i]], np.int32)
    np.savez_compressed(stem + ".npz", **{a: np.round(np.clip(b, -4, 4) * 8000).astype(np.int16) if a in ("balls", "hair", "fluid") or a.startswith("skin") else b
                                          for a, b in d.items()})
    with open(stem + ".json", "w", encoding="utf-8") as f:
        json.dump(dict(prims=[{a: q[a] for a in ("kind", "size", "mat", "look")} for q in w.prims], bodies=[dict(mat=b["mat"]) for b in w.skins],
                       balls=pic.get("balls"), hair=pic.get("hair"), fluid=pic.get("fluid"), cam=dict(height=2.35, at=(0, 0, .80))), f)
    n, soft, rub = F["frames"], [b["soft"] for b in w.bodies], []
    if "fluid" in d:                                         # wet: low soft pats and a rustle as strong as the flow
        F["events"][:, 6], soft = 0, [60]
        rub = np.cumsum(F["flow"]) * .12
    return dict(frames=n, same=list(range(n)), events=F["events"], rub=rub, mats=[q["mat"] for q in w.prims], soft=soft, balls=False,
                small=len(w.bodies) > 4, deep=0.0, calm=0.0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=SCENES)
    ap.add_argument("out")
    ap.add_argument("--res", default="720p")
    ap.add_argument("--samples", type=int, default=12)
    a = ap.parse_args()
    q = SCENES[a.name]
    M.play, LS.levels = play, lambda key: (q[1], q[2])
    M.make(a.name, a.out, a.name, a.res, a.samples, rounds=list(range(len(q[1]))), log=lambda m: print(m, flush=True))
