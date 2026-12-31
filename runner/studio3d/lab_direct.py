"""The director of a 3D video: which experiments, in which order, how good they are, camera for every scene, slow-motion repeats.

Rules: no machine twice in a video, never two of one group in a row, one kind of setting in at most two scenes, and machines,
colours, studios and lights the last videos had come last. An experiment (machine~variant) is used once, ever."""
import json
import os
import random
import shutil

import numpy as np

import lab_blend as LB
import lab_goal as LG
import lab_mix as LX

# scenes that are wide or start at the edge: not for the three narrow pictures of the thumbnail
WIDE = {"cannon", "pane", "jump", "domino", "duel", "storm", "hammer", "wreck", "yank", "dam", "spiral", "tank", "stairs"}
WIDE |= LB.WIDE | {"lawn", "roller", "magfield", "lavaflow", "meteor"}
ELEMENT = ("magfield", "lawn", "roller", "gears", "pond", "splash", "lavaflow", "meteor")          # nature and big forces: what people click on
# kinds of a reference video -> kinds of settings here
LIKE = {"soft": ("soft",), "material": ("soft",), "glass": ("height", "weight", "soft"), "weight": ("weight",), "liquid": ("liquid",), "hair": ("hair",), "magnet": ("magnet",), "balls": ("balls", "size"),
        "cubes": ("cubes", "speed", "angle", "chain"), "speed": ("speed", "angle"), "size": ("size",), "gravity": ("height",), "shape": ("soft",)}


def features(stem, frames):
    """what a viewer sees of a round, 60 moments: middle height, height spread, width, share in view, speed"""
    with np.load(stem + ".npz", allow_pickle=False) as D:
        q = [D[a].reshape(len(D["pos"]), -1, 3)[:, ::(7 if a not in ("manyp", "balls") else 1)].astype(np.float32) / 8000 for a in D.files
             if a in ("balls", "hair", "fluid", "manyp") or a.startswith("skin")]
    x = np.concatenate(q, 1)
    away = x[..., 2] < -3.5
    x = np.where(away[..., None], np.nan, x)
    seen = (x[..., 2] > -.35) & (np.abs(x[..., 0]) < 1.9) & (x[..., 2] < 2.4)
    share = seen.sum(1) / np.maximum(1, (~away).sum(1))
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        z = np.where(seen, x[..., 2], np.nan)
        X = np.where(seen, x[..., 0], np.nan)
        go = np.nan_to_num(np.nanmean(np.where(seen[1:] & seen[:-1], np.linalg.norm(np.diff(x, axis=0), axis=2), np.nan), 1)) * 30
        P = np.stack([np.nan_to_num(np.nanmean(z, 1)), np.nan_to_num(np.nanstd(z, 1)) * 1.5, np.nan_to_num(np.nanmean(X, 1)), np.nan_to_num(np.nanstd(X, 1)) * 1.3, share, np.r_[go, go[-1:]]], 1)
    return P, bool(np.isfinite(np.where(seen[..., None], x, 0)).all())


def judge(R, stems, kind=""):
    """-> (reason or "", rounds to keep, score, facts). Good = something happens within a second, it stays in the picture, and every
    round ends in another way. Rounds that only repeat the one before are taken out"""
    P, late = [], []
    for r, s in zip(R, stems):
        p, ok = features(s, r["frames"])
        if not ok or r["frames"] < 30:
            return "broken numbers", [], 0, {}
        P.append(p)
        move = np.nonzero(p[:, 5] > .12)[0]
        late.append(0.0 if r.get("acts") else move[0] / 30 if len(move) else 9.0)      # acts = a solid shape moves from the start
        if (p[:, 4] > .15).sum() < min(24 if s == stems[-1] else 40, .5 * len(p)):     # the strongest round may blow everything away
            return "out of the picture", [], 0, {}
    if min(late) > 1.1:
        return f"nothing happens for {min(late):.1f} s", [], 0, {}

    def end(p):                                              # the way there and the last picture
        n = len(p)
        return np.concatenate([p[int(n * q)][:5] for q in (.35, .6, .98)])
    E = [end(p) for p in P]
    keep = [0]
    for j in range(1, len(E)):
        if np.abs(E[j] - E[keep[-1]]).sum() > (.08 if kind in ("cubes", "balls", "size", "hair") else .22):       # more and smaller things look different anyway
            keep.append(j)
    if len(keep) < 2:
        return "the rounds look alike", [], 0, {}
    d = [float(np.abs(E[a] - E[b]).sum()) for a, b in zip(keep, keep[1:])]
    busy = float(np.mean([np.percentile(p[:, 5], 80) for p in P]))
    early = float(np.mean([p[:45, 5].max() for p in P]))
    score = min(3, np.mean(d)) + min(2, busy) + min(1.5, early / 2) + .25 * len(keep)
    return "", keep, float(score), dict(diff=round(float(np.mean(d)), 2), busy=round(busy, 2), early=round(early, 2))


def frame(stems):
    """moves the camera of all rounds of a scene as close as the action allows: what moves and the machine fill the picture, the
    camera never goes further back than the machine asks for -> how much closer"""
    U, R, fall, far = [], [], [], []                         # far = where things lie at the end, fall = how high the moving things are, one number a round
    for s in stems:
        with open(s + ".json", encoding="utf-8") as f:
            S = json.load(f)
        c = S["cam"]
        e, a = np.radians(c.get("tilt", 13)), np.radians(c.get("az", 0))
        right = np.array([np.cos(a), np.sin(a), 0])
        up = np.array([-np.sin(a) * np.sin(e), np.cos(a) * np.sin(e), np.cos(e)])
        tops = [-9.0]
        with np.load(s + ".npz", allow_pickle=False) as D:
            for k in D.files:
                if k in ("balls", "hair", "fluid", "manyp") or k.startswith("skin"):
                    x = D[k].reshape(len(D["pos"]), -1, 3)[::4]
                    x = x[:, ::max(1, x.shape[1] // 400)].reshape(-1, 3).astype(np.float32) / 8000
                    z = D[k][-1].reshape(-1, 3).astype(np.float32) / 8000
                    z = z[(z[:, 2] > -.1) & (np.abs(z[:, 0]) < 1.9)]
                    if len(z) and k.startswith("skin"):
                        far.append(np.percentile(z @ right, [5, 95]))
                    x = x[(x[:, 2] > -.1) & (np.abs(x[:, 0]) < 1.9)]
                    if len(x):
                        U.append(np.percentile(x @ right, [6, 94]))
                        v = np.percentile(x @ up, [2, 84])
                        R.append((v[0], v[0]))
                        tops.append(v[1])
            fall.append(max(tops))
            pos, rot = D["pos"][::6], D["rot"][::6]
        for i, q in enumerate(S["prims"]):
            z = q["size"]
            if q["kind"] == "box":
                h = z[:3]
            elif q["kind"] == "sphere":
                h = [z[0]] * 3
            elif q["kind"] == "ring":
                h = [z[0] + z[1], z[0] + z[1], z[1]]
            elif q["kind"] == "cyl":
                h = [z[0], z[0], z[1]]
            else:                                            # cone, funnel and others: two radii, half height
                h = [max(z[:2]), max(z[:2]), z[2] if len(z) > 2 else max(z)]
            if pos[0, i, 2] < -.05 or max(h) > 1.3:          # the stand, or a rod that leaves the picture
                continue
            C = np.array([(x, y, w) for x in (-1, 1) for y in (-1, 1) for w in (-1, 1)]) * h
            p = np.einsum("fab,vb->fva", rot[:, i], C) + pos[:, None, i]
            u, v = p @ right, p @ up
            U.append((u.min(1).mean() if len(u) < 3 else np.percentile(u.min(1), 10), np.percentile(u.max(1), 90)))
            R.append((np.percentile(v.min(1), 10), np.percentile(v.max(1), 90)))
    if not U:
        return 1.0
    at, H = np.array(c["at"], float), c["height"]
    U, R = np.array(U) - at @ right, np.array(R) - at @ up
    wide, lo, hi = 2 * np.abs(U).max(), max(R[:, 0].min(), -H * .42), min(max(R[:, 1].max(), np.median(fall) - at @ up), H * .5)     # a long fall may start above the picture
    h = float(np.clip(max((hi - lo) * 1.24, wide / 16 * 9 * 1.12), .74 * H, H))
    side = 0.0
    if far:                                                  # what rolled away and lies there must not touch the edge of the picture
        q = np.array(far) - at @ right
        a, b = min(q[:, 0].min(), U[:, 0].min()), max(q[:, 1].max(), U[:, 1].max())
        if max(-q[:, 0].min(), q[:, 1].max()) > .40 * h / 9 * 16:
            side = (a + b) / 2
            h = max(h, min(1.3 * H, (b - a) * 1.22 / 16 * 9))
    if h < .97 * H or side:
        at += right * side
        mid = lo - .13 * h + h / 2                           # a little of the stand below, the rest above
        at[2] += float(np.clip(mid, *sorted((-H / 2 + h / 2, H / 2 - h / 2)))) / np.cos(e)
        for s in stems:
            with open(s + ".json", encoding="utf-8") as f:
                S = json.load(f)
            S["cam"].update(height=h, at=[float(q) for q in at])
            with open(s + ".json", "w", encoding="utf-8") as f:
                json.dump(S, f)
    return h / H


WEAK = {"jump", "yank", "twist", "fountain", "rollers"}                                              # too little happens: not chosen any more


def fresh(kind, before, mem, used, rng):
    """a combination of the idea mixer that no video has had -> its name or None. In one video no place comes twice; the thing and the
    action change from scene to scene; what the last videos showed comes last"""
    A = LG.ALL
    gone = {LG.parse(k)[0] for k in used if LG.is_goal(k)}
    mine = [A[n]["blend"] for n in before if "blend" in A[n]]
    last = {LG.parse(k)[0] for v in mem["videos"][-8:] for k in v.get("keys", []) if LG.is_goal(k)} | {n for n in before}
    for no in (gone | set(before), last):                    # all used up: then the ones that were not in the last 8 videos, in a new variant
        C = [n for n in LB.GOOD if n not in no and A[n]["blend"][1] not in [b[1] for b in mine] and (not kind or A[n]["kind"] in LIKE.get(kind, ()))]
        if C:
            break
    late = [A[n]["blend"] for v in mem["videos"][-4:] for n in {LG.parse(k)[0] for k in v.get("keys", []) if LG.is_goal(k)} if "blend" in A.get(n, {})]
    things, acts = [b[2] for b in mine], [b[0] for b in mine]

    def bad(n):
        a, w, t = A[n]["blend"]
        return (3 * things.count(t) + 2.0 * acts.count(a) + 4 * (t in things[-1:]) + 4 * (a in acts[-1:]) + 2 * (A[n]["kind"] in [A[x]["kind"] for x in before[-1:]])
                + 3 * sum((w, t) == b[1:] for b in late) + 2 * sum((a, w) == b[:2] for b in late) + .5 * sum(w == b[1] for b in late) + rng.random() * 3)
    return min(sorted(C), key=bad) if C else None


def choose(kind, before, mem, used, rng):
    """the next experiment -> key without its dress. before = machines already in this video, in order"""
    A = {n: q for n, q in LG.ALL.items() if "blend" not in q}
    hand = [n for n in before if n in A]
    if len(hand) * 4 >= len(before) or not before:           # three new combinations, then one of the hand-made scenes, and so on
        n = fresh(kind, before, mem, used, rng) if before else None
        for i in range(200 if n else 0):
            key = f"goal:{n}~{rng.randrange(60 + 40 * i) if i else LB.GOOD[n]}"        # first the very one that was looked at
            if key not in used:
                return key
    before = hand
    past = [[LG.parse(k)[0] for k in v.get("keys", []) if LG.is_goal(k)] for v in mem["videos"][-10:]]
    count = lambda n: sum((i + 1) / len(past) for i, v in enumerate(past) if n in v)                               # noqa: E731  newer = worse
    C = [n for n in A if n not in before and n not in WEAK]
    if not C:
        raise RuntimeError("no machine left for this video")
    if not kind and sum(n not in CALM for n in before) < 2:  # a strong scene to open and one to close, always
        C = [n for n in C if n not in CALM] or C
    elif not kind and sum(n in CALM for n in before) >= max(1, (len(before) + 1) // 4):     # at most every fourth scene is a calm one
        C = [n for n in C if n not in CALM] or C
    kinds = [A[n]["kind"] for n in before]
    same = [n for n in C if A[n]["kind"] in LIKE.get(kind, ())] if kind else []
    C = same or C
    C = [n for n in C if A[n]["kind"] not in kinds] or [n for n in C if kinds.count(A[n]["kind"]) < 2] or C
    C = [n for n in C if not before or A[n]["group"] != A[before[-1]]["group"]] or C
    low = min(count(n) for n in C)
    n = rng.choice([x for x in C if count(x) <= low + .15])
    new = [x for x in ELEMENT if x in C and A[x]["kind"] not in kinds]
    if not kind and new and sum(x in ELEMENT for x in before) < 2 and rng.random() < .75:       # one or two of them in every video, the longest unseen first
        n = min(new, key=lambda x: (count(x), rng.random()))
    for i in range(1000):
        key = f"goal:{n}~{rng.randrange(0, 60 + 40 * i)}"
        if key not in used:
            return key
    raise RuntimeError(f"{n} has no new variant")


# The eye must go to the action: a calm wall, a stand of pale stone, one strong colour. A video is bright or dark, never mixed.
BRIGHT = ("beige", "sand", "cream", "pearl", "ice", "fog", "dusk", "sage", "blush", "peach", "lilac", "sky")
WARM = ("amber", "violet", "terra", "lagoon", "honeydew")                                                      # strong coloured studios with wood
DARK = ("graphite", "night", "navy", "slate", "mocha", "pine", "berry")
ROUND = {"melt", "twist", "hourglass", "tube", "spiral", "centrifuge", "vase", "statue", "cascade", "tower", "fountain", "spinpaint", "pool", "galton"}     # look the same from every side


ROUND |= LB.ROUND


def theme(mem, rng):
    """the style of a whole video: three studios that belong together, two lights, two stands, one stone, one metal, four colours, side of
    the camera. What the last videos had is not taken; the same style never comes twice"""
    old = [v["theme"] for v in mem["videos"] if v.get("theme")]
    key = lambda t: (tuple(sorted(t["looks"])), t["stone"], t["metal"], tuple(sorted(t["lights"])), tuple(sorted(t["stands"])))                 # noqa: E731
    was = [t["looks"][0] in DARK for t in old[-3:]]
    done, near = {key(t) for t in old}, old[-6:]
    lately = lambda x: sum((i + 1) * (x in (t["looks"] + [t["stone"], t["metal"]])) for i, t in enumerate(near))   # noqa: E731  newer = worse
    best = None
    for _ in range(400):
        dark = not any(was) and rng.random() < (.75 if len(was) == 3 else .3)       # about every fourth video is a dark one
        warm = not dark and rng.random() < (.15 if any(t["looks"][0] in WARM for t in old[-1:]) else .75)         # about every second video
        looks = rng.sample(DARK if dark else WARM if warm else BRIGHT, 3)
        ok = [c for c in LG.COLOURS if sum(c in LX.CLASH.get(x, []) for x in looks) <= 1]
        if len(ok) < 5:
            continue
        t = dict(looks=looks, stone=rng.choice(["wood", "wood", "marble"] if warm else ["marble", "granite"]), metal=rng.choice([x for x in LG.METALS if x != "ink"]), lights=rng.sample(["soft", "side", "cool"] if dark else LG.LIGHTS, 2), stands=rng.sample(LG.STANDS, 2), thumb=rng.choice([x for x in ("worlds", "worlds", "three", "two") if x not in [q.get("thumb") for q in old[-1:]]]), colours=rng.sample(ok, 5))
        if key(t) in done:
            continue
        bad = sum(lately(x) for x in looks) + 2 * lately(t["stone"]) + lately(t["metal"]) + sum(set(t["lights"]) == set(q["lights"]) for q in near[-3:]) + sum(set(t["stands"]) == set(q["stands"]) for q in near[-3:]) + sum(len(set(t["colours"]) & set(q["colours"])) for q in near[-1:])
        if best is None or bad < best[0]:
            best = (bad, t)
    return best[1]


def dress(key, slot, walls, mem, rng, T):
    """colour, studio, light, stand of one scene out of the style T of the video: not those of the scene before"""
    new = lambda pool, name, n=1: [x for x in pool if x not in [q[name] for q in walls[-n:]]] or list(pool)          # noqa: E731
    look, hue = rng.choice(new(T["looks"], "look")), slot.get("hue")
    ok = [c for c in T["colours"] if c not in LX.CLASH.get(look, [])] or T["colours"]
    if key.startswith("goal:twist"):                         # a known video of another channel twists red jelly on wood
        ok = [c for c in ok if c != "red"] or [c for c in LG.COLOURS if c != "red"]
    if hue is not None:                                      # never the colour the reference video had there
        ok = [c for c in ok if min(abs(LX.HUE[c] - hue), 360 - abs(LX.HUE[c] - hue)) > 40] or ok
    seen = [w["colour"] for w in walls]
    if all(c in seen for c in ok):                           # no colour twice in a video while there is a new one that suits the wall
        ok = [c for c in LG.COLOURS if c not in seen and c not in LX.CLASH.get(look, []) and (hue is None or min(abs(LX.HUE[c] - hue), 360 - abs(LX.HUE[c] - hue)) > 40)] or ok
    ok = new(ok, "colour")
    ok = [c for c in ok if seen.count(c) == min(seen.count(x) for x in ok)]          # every colour once before one comes again
    q = dict(look=look, colour=rng.choice(ok), light=rng.choice(new(T["lights"], "light")), stand=rng.choice(new(T["stands"], "stand")), slow=round(rng.uniform(1.15, 1.45), 2))
    walls.append(q)
    r = slot.get("rounds") or 0
    return f"{key}@{q['colour']},{q['look']},l-{q['light']},s-{q['stand']},t-{T['stone']},m-{T['metal']}" + (f",r{r}" if r else "") + f",x{q['slow']:.2f}"


CALM = {"jump", "tank", "hourglass", "tube", "galton", "spiral", "twist", "pool", "centrifuge", "yank", "net"}      # good between, never first or last


def order(S, rng):
    """the strongest scene opens, the second strongest closes; between them no two of one group side by side"""
    calm = lambda s: LG.parse(s["key"])[0] in CALM                                                               # noqa: E731
    T = sorted(S, key=lambda s: (calm(s), -s["score"]))
    first = next((s for s in T if len(s["labels"]) >= 3 and LG.parse(s["key"])[0] not in WIDE and not calm(s)), T[0])
    T.remove(first)
    last = T.pop(0) if T else None
    group = lambda s: LG.ALL[LG.parse(s["key"])[0]]["group"]                                                       # noqa: E731
    best = None
    for _ in range(200):
        rng.shuffle(T)
        L = [first] + T + ([last] if last else [])
        bad = sum(group(a) == group(b) for a, b in zip(L, L[1:])) + sum(LG.parse(a["key"])[2]["look"] == LG.parse(b["key"])[2]["look"] for a, b in zip(L, L[1:])) + 2 * sum(LG.parse(a["key"])[2]["colour"] == LG.parse(b["key"])[2]["colour"] for a, b in zip(L, L[1:]))
        if best is None or bad < best[0]:
            best = (bad, list(L))
        if not bad:
            break
    return best[1]


def _turns(A, B, u):
    """between two sets of rotation matrices"""
    U, _, V = np.linalg.svd(A * (1 - u) + B * u)
    return (U @ V).astype(np.float32)


def _film(go, n, slow, most):
    """the moments of the replay: slow through the biggest second, then up to normal speed and on to the very end of the round"""
    w = min(30, n // 2)
    a = int(np.convolve(go, np.ones(w), "valid")[2:max(3, n - w - 1)].argmax()) + 2
    t0 = max(1, a - 9)
    for fast in np.arange(1.0, 3.01, .1):
        t = [float(t0)]
        while t[-1] < n - 1.01:
            u = float(np.clip((t[-1] - a - w) / 14, 0, 1))
            t.append(t[-1] + (1 - u) / slow + u * fast)
        if len(t) <= most:
            break
    t = np.minimum(np.array(t), n - 1.01)
    return t, int(np.searchsorted(t, a + w + 7))            # and how long it is slow


# where the camera of a replay stands: (degrees around, height angle, how close); never where the scene was seen from before
ANGLES = dict(low=((-42, 42), (4, 7), (.74, .82)), high=((-28, 28), (38, 46), (.80, .88)), side=((-58, 58), (11, 16), (.76, .84)))


def view_of(machine, view):
    """what is round looks different only from above; two things far apart would cover the words from above"""
    if machine.startswith("press."):                         # from above the plate would hide what it presses
        return "side" if view == "high" else view
    return "high" if machine in ROUND or machine in ("walls", "brushwalls") else "low" if machine == "duel" and view == "high" else view


def _fit(S, X, H, near, Y, whole=None, first=0):
    """the camera S["cam"] looks at the middle of everything that moves (points X; Y = in the slow part), as close as near * H,
    further back only when the machine or the row at the start would be cut off: what flies away may leave the picture"""
    c = S["cam"]
    e, a = np.radians(c["tilt"]), np.radians(c["az"])
    right = np.array([np.cos(a), np.sin(a), 0])
    up = np.array([-np.sin(a) * np.sin(e), np.cos(a) * np.sin(e), np.cos(e)])
    u, v, need = [], [], 0.0
    q = X[:max(1, first)][(X[:max(1, first), 2] > -.1) & (np.abs(X[:max(1, first), 0]) < 1.5)] @ right       # how wide everything is before it starts
    if len(q):
        need = float(np.ptp(np.percentile(q, [2, 98]))) / 16 * 9 * 1.12
    for x in (X, Y):
        x = x[(x[:, 2] > -.1) & (np.abs(x[:, 0]) < 1.5) & (np.abs(x[:, 1]) < (.75 if c["tilt"] > 30 else 1.5))]   # from above, what flies to the camera would pull the view down
        if len(x):
            u.append(np.percentile(x @ right, [2, 98]))
            v.append(np.percentile(x @ up, [2, 95]))
    if not u:
        return
    for q, p in zip(S["prims"], whole if whole is not None else []):                    # a bowl or glass must not be cut off
        z = q["size"]
        w, k = (z[0], z[1]) if q["kind"] in ("cyl", "ring") else (max(z[:2]), z[2] if len(z) > 2 else z[0])
        if -.02 < p[2] < 3 and max(w, k) < .85 and abs(p[0]) < 1.5:
            C = np.array([(w * x, w * y, k * s) for x, y in ((1, 0), (-1, 0), (0, 1), (0, -1)) for s in (-1, 1)]) + p
            u.append(np.array([(C @ right).min(), (C @ right).max()]))
            v.append(np.array([(C @ up).min(), (C @ up).max()]))
            need = max(need, 1.12 * (max(q[1] for q in v[2:]) - min(q[0] for q in v[2:])))
    u, v = (np.array([np.min(q, 0)[0], np.max(q, 0)[1]]) for q in (u, v))
    wide, high = u[1] - u[0], v[1] - v[0]
    h = float(np.clip(max(high * 1.3, wide / 16 * 9 * 1.36), near * H, max(.9 * H, min(1.5 * H, need))))
    at = np.array(c["at"], float)
    at += right * (u.mean() - at @ right)
    lift = np.clip(v[0] - .13 * h + h / 2 - at @ up, -.45 * h, .45 * h) / np.cos(e)
    at[2] += float(lift)
    c.update(height=h, at=[float(q) for q in at])


def replay(stem, out, r, rng, slow=2.4, seconds=6.5, view=None):
    """the best second of a round once more, and what comes of it: slow motion, from another side and closer -> facts of the new round"""
    P, _ = features(stem, r["frames"])
    n = min(r["frames"], len(P))
    if n < 40:
        return None
    go = np.nonzero(P[:n, 5] > .02)[0]                       # the result is held for a moment, not longer
    n = max(40, min(n, int(go[-1]) + 22 if len(go) else n))
    t, until = _film((P[:, 5] * np.clip(P[:, 4] * 1.5, 0, 1))[:n], n, slow, int(seconds * 30))
    i, u = t.astype(int), t - t.astype(int)
    D = np.load(stem + ".npz", allow_pickle=False)
    d = {}
    for k in D.files:
        q = D[k]
        if k.startswith("face"):
            d[k] = q
        elif k == "rot":
            d[k] = np.stack([_turns(q[x], q[x + 1], v) if v > 0 else q[x] for x, v in zip(i, u)])
        else:
            m = u.reshape(-1, *[1] * (q.ndim - 1)).astype(np.float32)
            x, y = q[i].astype(np.float32), q[i + 1].astype(np.float32)
            if k == "manyq":
                y = y * np.where((x * y).sum(-1, keepdims=True) < 0, -1, 1)
            z = np.where(x == y, x, x * (1 - m) + y * m)     # what stands still stays exactly where it is
            if k.startswith("skin") or k == "balls":         # shards wait far below until the glass breaks: no slide from there
                far = (np.abs(x - y).max(-1, keepdims=True) > (8000 if q.dtype == np.int16 else 1.0))
                z = np.where(far, x, z)
            d[k] = np.round(z).astype(np.int16) if q.dtype == np.int16 else z / np.linalg.norm(z, axis=-1, keepdims=True) if k == "manyq" else z.astype(q.dtype)
    np.savez_compressed(out + ".npz", **d)
    with open(stem + ".json", encoding="utf-8") as f:
        S = json.load(f)
    c = S["cam"]
    around, tilt, near = ANGLES[view or rng.choice(list(ANGLES))]
    before = c.get("az", 0)
    turn = max(around, key=lambda a: (abs(a - before) > 34, rng.random()))       # clearly another side than before
    if any(q["mat"] == "floor" for q in S["prims"]):         # from lower down one would see where the floor ends
        tilt = max(tilt[0], 11), max(tilt[1], 14)
    S["cam"] = dict(c, az=turn, tilt=round(rng.uniform(*tilt), 1))
    X = [d[k].reshape(len(t), -1, 3)[::6] for k in d if k in ("balls", "hair", "fluid", "manyp") or k.startswith("skin")]
    X, Y = (np.concatenate([x[:m, ::max(1, x.shape[1] // 400)].reshape(-1, 3).astype(np.float32) / 8000 for x in X]) for m in (None, until // 6 + 1))
    _fit(S, X, c["height"], rng.uniform(*near), Y, d["pos"][0].astype(float) if view == "high" else None, len(X) // max(1, len(range(0, len(t), 6))))
    with open(out + ".json", "w", encoding="utf-8") as f:
        json.dump(S, f)
    E = np.array(r["events"], float).reshape(-1, 7)
    E = E[(E[:, 0] >= t[0] / 30) & (E[:, 0] < t[-1] / 30)]
    E[:, 0] = np.interp(E[:, 0] * 30, t, np.arange(len(t))) / 30
    E[:, 5 - 1] *= .7                                        # softer than the first time
    rub = np.interp(t, np.arange(len(r["rub"])), r["rub"]) if len(r["rub"]) else np.zeros(0)
    old, same = r["same"], [0]
    for x in range(1, len(t)):                               # pictures of the rest are drawn once
        q = same[-1]
        same.append(q if old[i[x] + 1] == old[i[q]] else x)
    return dict(r, frames=len(t), same=same, events=E.round(4).tolist(), rub=[round(float(x), 4) for x in rub], replay=True, slow_until=until)


def thin(work, i, keep):
    """rounds that are not shown are removed, the others move up"""
    for new, old in enumerate(keep):
        if new != old:
            for e in (".npz", ".json"):
                shutil.move(os.path.join(work, f"s{i:02d}r{old}{e}"), os.path.join(work, f"s{i:02d}r{new}{e}"))
