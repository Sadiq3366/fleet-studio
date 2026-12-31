"""Search texts of a 3D video: description, hashtags, tags and the texts of the Short.
Only words that are true for this video: they come from the scenes that are really in it."""
import random
import re

import lab_goal as LG
import lab_thumb

# what is in a scene -> (search words, hashtag)
THING = dict(jelly=(["soft body simulation", "jelly simulation"], "#softbody"), rod=(["soft body simulation"], "#softbody"), stack=(["jelly simulation"], "#jelly"), sheet=(["cloth simulation"], "#clothsimulation"),
             glass=(["glass breaking simulation", "glass shattering"], "#glass"), balls=(["ball simulation", "steel balls"], "#balls"), cubes=(["cubes simulation", "destruction simulation"], "#destruction"),
             brush=(["hair simulation"], "#hairsimulation"), paint=(["fluid simulation", "paint simulation"], "#fluidsimulation"), water=(["water simulation", "fluid simulation"], "#fluidsimulation"),
             lava=(["lava simulation", "fluid simulation"], "#lava"))
MACHINE = dict(magfield=(["magnet simulation", "magnetic balls"], "#magnet"), crane=(["magnet simulation"], "#magnet"), duel=(["magnet simulation"], "#magnet"), lawn=(["grass simulation"], "#grass"),
               roller=(["grass simulation", "giant roller"], "#grass"), gears=(["gears crushing", "soft body simulation"], "#gears"), pond=(["water simulation", "fluid simulation"], "#fluidsimulation"),
               lavaflow=(["lava simulation", "lava flow"], "#lava"), meteor=(["meteor simulation", "destruction simulation"], "#meteor"), domino=(["domino simulation"], "#domino"), wreck=(["wrecking ball", "destruction simulation"], "#destruction"),
               dam=(["fluid simulation", "dam break simulation"], "#fluidsimulation"), melt=(["melting gold", "fluid simulation"], "#gold"))
KIND = dict(soft=(["soft body simulation"], "#softbody"), liquid=(["fluid simulation"], "#fluidsimulation"), hair=(["hair simulation"], "#hairsimulation"), magnet=(["magnet simulation"], "#magnet"),
            cubes=(["cubes simulation"], "#destruction"), balls=(["ball simulation"], "#balls"))
ACT = dict(press=["press simulation"], strike=["impact simulation"], shot=["cannon simulation"], spin=["spinning simulation"])
CHANGE = dict(weight="1 kg vs 100 kg", speed="speed comparison", height="drop test")
BASE = ["3d physics simulation", "satisfying video", "oddly satisfying", "physics simulation", "3d simulation", "satisfying 3d animation", "satisfying simulation"]
MORE = ["blender simulation", "simulation compilation", "relaxing video", "no talking", "3d animation", "3d comparison", "blender 3d", "satisfying compilation", "simulation"]
ASK = ["Which scene was the most satisfying? Tell us in the comments!", "Which round surprised you most? Tell us in the comments!", "Did you guess the last round right? Tell us in the comments!",
       "Which scene should come back even stronger? Write it in the comments!"]
JOIN = ["Subscribe for new satisfying 3D simulations.", "Subscribe if you want to see the next 3D physics tests.", "Like and subscribe for more oddly satisfying 3D simulations."]


def about(key):
    """-> (search words, hashtag) of one scene"""
    if not LG.is_goal(key):
        return [], None
    n = LG.parse(key)[0]
    act, thing = (n.split(".")[0], n.split(".")[2]) if n.count(".") == 2 else (n, None)
    kind = LG.ALL[n]["kind"]
    w, h = THING.get(thing) or MACHINE.get(n) or KIND.get(kind) or ([], None)
    return w + ACT.get(act, []) + ([CHANGE[kind]] if kind in CHANGE else []), h


def who(s):
    return s["name"].split(": ", 1)[-1]


def low(t):
    """a scene name inside a sentence"""
    return re.sub(r"^(A|The) ", lambda m: m[0].lower(), t)


def mix(L, n):
    """one of every scene first, then the second words: no kind takes all the room"""
    out = []
    for i in range(max(map(len, L), default=0)):
        out += [w[i] for w in L if i < len(w) and w[i] not in out]
    return list(dict.fromkeys(out))[:n]


def texts(P, title, chapters):
    """-> description, tags, title and description of the Short"""
    rng, S, k4 = random.Random(P["seed"] + 11), [s for s in P["scenes"] if not s.get("teaser")], P["res"] == "4k"
    A = [about(s["key"]) for s in S]
    topics, hot = mix([a[0] for a in A], 14), list(dict.fromkeys(a[1] for a in A if a[1]))
    star = P["scenes"][P["star"]]
    top = [P["scenes"][i] for i, _ in P.get("worlds") or []] or [star] + [s for s in S if s["key"] != star["key"]][:2]
    names = list(dict.fromkeys(low(who(s)) for s in top))[:3]
    say = ", ".join(names[:-1]) + (" and " if len(names) > 1 else "") + names[-1]
    kinds = [t for t in topics if t.endswith("simulation")][:4]
    lead = rng.choice(["Satisfying 3D physics simulations{q}: {s}.", "Oddly satisfying 3D physics simulation{q}: {s}.", "{n} satisfying 3D simulations{q}: {s}, and more."]).format(q=" in 4K" if k4 else "", s=say, n=len(S))
    lead = lead[0].upper() + lead[1:]
    tags3 = ["#satisfying", "#3danimation", "#physics"]
    hashes = list(dict.fromkeys(tags3 + hot[:4] + ["#oddlysatisfying", "#simulation", "#blender3d"]))[:10]
    body = [lead,
            f"In every scene one thing changes from round to round, and the last round is the strongest. You will see {', '.join(kinds[:-1]) + ' and ' + kinds[-1] if len(kinds) > 1 else 'real physics'} with slow motion replays." if kinds else
            "In every scene one thing changes from round to round, and the last round is the strongest.",
            rng.choice(ASK) + "\n" + rng.choice(JOIN),
            "SCENES\n" + "\n".join(chapters),
            "Every scene was simulated for this video and rendered in Blender. No music, no talking: every sound belongs to something you see.",
            " ".join(hashes)]
    tags, size = [], 0
    for t in BASE[:5] + topics + (["4k satisfying video"] if k4 else []) + BASE[5:] + MORE:
        need = len(t) + 3                                    # YouTube counts the comma and the quotes too, 500 in all
        if t not in tags and size + need <= 480 and len(tags) < 30:
            tags.append(t)
            size += need
    last = star["labels"][-1]
    st = f"{who(star)}: Wait for {last}!" if re.match(r"[\d.,]+ ", last) else f"{who(star)}: Wait for the Last Round!"
    if len(st) > 80:
        st = who(star)[:80]
    h = about(star["key"])[1]
    sd = f"{who(star)} - a satisfying 3D physics simulation. One thing changes from round to round. Wait for the last one!\n\n{JOIN[0]}\n\n" + \
         " ".join(dict.fromkeys(["#shorts", "#satisfying", "#3danimation"] + ([h] if h else []) + ["#physics", "#oddlysatisfying"]))
    return "\n\n".join(body), tags, st, sd
