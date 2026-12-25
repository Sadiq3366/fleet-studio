"""Which scenes of the 2D library (world.py) make the next video: nothing is ever shown twice, neighbours are never alike,
and the first scene (= thumbnail and title) differs from the last videos."""
import random
import re

import world

OLD = {"split", "rings", "turf"}                             # hand-made scenes: they were in every video until 2026-12-25 and are used up
# words of a reference video -> what we show instead (own scenes, only the same kind of thing happens)
LIKE = [(r"water|liquid|fluid|rain|flood|lava|honey|paint|melt|pour|\bsea\b|\bdam\b", ["water", "float"], []), (r"sand|grain|dust|hourglass|powder", ["sand"], []),
        (r"glass|shatter|crack|break|smash|destr|crush|press|\begg|geode|\bice\b", ["glass", "bricks"], ["jaws", "pistons", "clapper", "pendulum", "pendulums"]),
        (r"slic|\bcut|blade|saw|blender|halves|pieces", ["cloth", "jelly"], ["scissors", "fan", "jaws", "spiral"]), (r"soft|jelly|slime|squish|rubber|bounc|elastic", ["jelly", "rings"], []),
        (r"rope|noodle|chain|snake|worm|string|hair", ["noodles"], ["snake", "comb"]), (r"cloth|fabric|\bnet\b|paper|flag", ["cloth"], []), (r"race|winner|first to|wins?\b|fastest|\bvs\b", ["all", "water"], []),
        (r"brick|block|tower|domino|wall|cube|floor", ["bricks"], ["cubes", "steps"]), (r"weigh|heav|\bkg\b|sink|float", ["float"], ["seesaw", "twoseesaws"]),
        (r"gear|machine|spinn?|wheel|rotor|windmill|\barms?\b", ["bricks", "noodles", "all"], ["gears", "biggear", "wheel", "twowheels", "ferris", "fan", "spinners"]),
        (r"\brings?\b|circle|escape|spiral|hole|portal", ["rings"], ["cage", "doublecage", "spiral", "funnel"]), (r"ball|marble|bubble|split|doubl|multipl|\bx\d", ["balls"], ["pegs", "bumpers", "stars"])]


KINDS = dict(liquid="water", hair="noodle", soft="jelly", cubes="brick", balls="balls", speed="gear", material="race", weight="heavy", glass="glass", gravity="", size="", shape="", magnet="balls", all="race")


def names_of(info):
    """what happens in a video, from its chapter names; without chapters from its title and description"""
    import urlref
    ch = info.get("chapters") or urlref.chapters_from_text(info.get("description") or "")
    if len(ch) >= 3:
        return [str(q[0])[:90] for q in ch if not urlref.NOT_SIM.search(q[0])][:40]
    return [q.strip()[:90] for q in [info.get("title") or "", *re.split(r"[\n.,!?|]", info.get("description") or "")] if len(q.strip()) > 3][:40]


def from_url(url, log=print):
    """the idea of a 2D reference video, read on the user's PC: only words and numbers"""
    import urlref
    m = urlref.ID.search(url or "")
    if not m:
        raise RuntimeError("not a YouTube video link")
    info = urlref.page(m.group(1))
    r = dict(source=info["title"], seconds=info["seconds"], names=names_of(info), scenes=[])
    if len(info.get("chapters") or []) < 3 and len({tuple(q[0]) for q in wishes(r)}) < 3:                                   # nothing useful in the texts: read the words inside the preview pictures
        try:
            import os
            import sys
            sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "studio3d"))
            import lab_ref
            seen = lab_ref.analyse(url, lambda q: log(str(q).encode("ascii", "replace").decode()), info)["scenes"]
            r["names"] = [KINDS.get(q["kind"].split("+")[0], "") for q in seen]             # what is really seen is better than a guess from the text
        except Exception as e:                               # noqa: BLE001
            log(f"  pictures not readable: {e}")
    if not wishes(r):
        raise RuntimeError("the kinds of scenes in this video could not be recognised")
    r["scenes"] = [dict(kind=ts[0], levels=[], seconds=0, hue=None) for ts, _ in wishes(r)]
    return dict(source="", seconds=r["seconds"], scenes=r["scenes"])     # their names and texts stay on this PC


def wishes(recipe):
    """kinds of scenes a reference video has -> [(materials, machines), ...]"""
    out = []
    recipe = recipe or {}
    for name in recipe.get("names") or [KINDS.get(str(s.get("kind", "")).split("+")[0], str(s.get("kind", ""))) for s in recipe.get("scenes") or []]:
        for rx, things, ms in LIKE:
            if re.search(rx, name.lower()):
                out.append((things, ms))
                break
    return out


def candidates(rng, n, used, recipe=None):
    """n new scenes. used = list of all keys ever shown, oldest first"""
    old = {k for k in used if k.startswith("w|")}
    recent = [world.split(k) for k in used if k.startswith("w|")][-600:]
    pairs = {frozenset(q[:2]) for q in recent}
    meets = {(m, q[2]) for q in recent[-150:] for m in q[:2]}
    want, out, seen = wishes(recipe), [], {}
    things = list(world.THINGS)
    last = [q[2] for q in recent[-16:]]
    skip = set() if want else set(rng.sample([t for t in things if t in last] or things, 2))        # every video leaves other materials out
    M = list(world.MACHINES)
    busy = {m: 0 for m in M}
    for i in range(n * 60):
        if len(out) == n:
            break
        easy = i > n * 40
        ts, ms = want[len(out) % len(want)] if want and rng.random() < .75 else ([t for t in things if t not in skip], [])
        t = rng.choice(ts)
        s = rng.choice(list(world.THINGS[t][1]))
        a, b = rng.sample(M, 2)
        if ms and rng.random() < .6:
            a = rng.choice([m for m in ms if m != b] or [a])
        k = f"w|{a}+{b}|{t}|{s}"
        if k in old or k in out or seen.get((t, s), 0) >= 1 + i // (n * 20) or max(busy[a], busy[b]) > (1 if easy else i // (n * 25)):
            continue
        if not easy and (frozenset((a, b)) in pairs or (a, t) in meets or (b, t) in meets):
            continue
        busy[a] += 1
        busy[b] += 1
        seen[t, s] = seen.get((t, s), 0) + 1
        out.append(k)
    return out


def choose(best, minutes, used, rng):
    """best = {key: (penalty, scene)} -> scenes in playing order"""
    opened = [k[5:].split("|", 2)[2] for k in used if k.startswith("open|w|")][-12:]
    pool = sorted(best.values(), key=lambda x: x[0] + rng.random() * 1.5)
    kind = lambda c: tuple(c["key"].split("|")[2:]) if c["key"].startswith("w|") else (c["key"], "")                # noqa: E731
    ms = lambda c: c["key"].split("|")[1].split("+") if c["key"].startswith("w|") else [c["key"]]                     # noqa: E731
    strong = ("water", "jelly", "glass", "all", "float", "sand", "noodles", "bricks", "rings")          # looks best in the first seconds
    first = [c for p, c in pool if c["key"].startswith("w|") and "|".join(kind(c)) not in opened and kind(c)[0] in strong] or [c for p, c in pool if c["key"].startswith("w|")]
    if not first:
        raise RuntimeError("no good first scene found")
    new = [c for c in first if kind(c)[0] not in [o.split("|")[0] for o in opened[-3:]]] or first
    pick, total = [new[0]], new[0]["total"]
    for cap in (1, 2, 3):                                    # how often one material, one machine or one question may come
        for p, c in pool:
            if c in pick or total >= minutes * 60:
                continue
            if any(set(ms(q)) == set(ms(c)) for q in pick) or sum(kind(q)[0] == kind(c)[0] for q in pick) >= cap or any(kind(q) == kind(c) for q in pick) and cap < 3 or sum(m in ms(q) for q in pick for m in ms(c)) >= cap + (cap > 1):
                continue
            pick.append(c)
            total += c["total"]
    head, rest = pick[0], pick[1:]
    good, most = pick, 99
    for _ in range(4000):                                    # never the same material twice in a row, never the same question
        rng.shuffle(rest)
        o = [head] + rest
        bad = sum(3 * (kind(a)[0] == kind(b)[0]) + (kind(a)[1] == kind(b)[1]) for a, b in zip(o, o[1:]))
        if bad < most:
            good, most = o[:], bad
        if not bad:
            break
    return good


def title(clips, rng, before=()):
    """one title for this video only: it names what happens in the first scene"""
    c, n = clips[0], len(clips)
    a, b, t, s = world.split(c["key"])
    L = [q[0].title() for q in world.THINGS[t][1][s]]
    who, m1, m2 = world.THINGS[t][0], world.MACHINES[a][1].title(), world.MACHINES[b][1].title()
    who = who.title()
    verb = "Meet" if t in ("balls", "bricks", "noodles", "rings", "float", "all") else "Meets"
    q = world.ask(t, s)
    T = [f"{who} vs {m1.replace('A ', '', 1)}: {n} Satisfying Physics Simulations", f"{q} {n} Satisfying Simulations", f"{L[0]} to {L[-1]}: {who} vs {m1} - {n} Satisfying Simulations",
         f"{n} Oddly Satisfying Simulations: {who}, {m1} and {m2}", f"Can {who} Get Through {m1}? {n} Physics Simulations", f"{L[0]} vs {L[-1]} in {m1}: {n} Satisfying Tests",
         f"{who} {verb} {m1} and {m2} - {n} Relaxing Simulations"]
    rng.shuffle(T)
    return next((x for x in T if len(x) <= 98 and x not in before), T[0][:98])
