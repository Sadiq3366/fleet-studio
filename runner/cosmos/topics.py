"""The ideas: every video answers one question about space. All topics stand in one fixed order (the 10-year plan); a used topic never comes back.

    python cosmos/topics.py plan OUT.csv      writes the whole plan"""
import colorsys
import itertools
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.dirname(HERE) not in sys.path:
    sys.path.insert(0, os.path.dirname(HERE))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from cosmos import data as D, ray as R, scenes as S, things as TH  # noqa: E402

A = D.A
D.METRIC["temp"] = ("Surface temperature", "How hot is a star?", "°C", 0, "Star Heat")
D.METRIC["mass"] = ("Mass", "Which one is the heaviest?", "Earths", 1, "Mass")
D.METRIC["holes"] = ("Mass", "How heavy is a black hole?", "Suns", 0, "Mass")
_value = D.value


def value(k, m):
    q = A[k]
    if m == "temp":
        return round(q["temp"] - 273, -2) if q.get("temp") else None
    if m == "mass":
        return q["mass"] / 5.97 if q.get("mass") and k != "sun" else None
    if m == "holes":
        return q.get("suns_mass")
    return _value(k, m)


D.value = value
SOLAR = [k for k, q in A.items() if q["kind"] not in ("star", "hole", "exo", "thing")]
FAMOUS = ["earth", "mars", "jupiter", "saturn", "venus", "moon", "neptune", "uranus", "mercury", "pluto", "titan", "europa", "io", "ganymede", "enceladus", "ceres", "callisto", "triton", "charon", "iapetus", "vesta", "mimas", "rhea", "dione", "tethys"]
STARS, HOLES, EXO = D.SETS["stars"], D.SETS["holes"], [k for k in D.SETS["exo"] if A[k]["kind"] == "exo"]
SETS = {"planets": ("The 8 Planets", D.PLANETS), "rocky": ("Rocky Worlds", D.SETS["rocky"]), "giants": ("Earth and the Giants", D.SETS["giants"]), "bigmoons": ("The Biggest Moons", D.SETS["bigmoons"]), "jupitermoons": ("Jupiter's Moons and Ours", D.SETS["jupitermoons"]),
        "saturnmoons": ("Saturn's Moons", D.SETS["saturnmoons"]), "small": ("Tiny Worlds", D.SETS["small"]), "ocean": ("Ocean Worlds", D.SETS["ocean"]), "inner": ("The Inner Planets", ["mercury", "venus", "earth", "mars"]),
        "outer": ("The Outer Worlds", ["jupiter", "saturn", "uranus", "neptune", "pluto"]), "dwarfs": ("Dwarf Worlds", ["pluto", "charon", "ceres", "vesta"])}
WORD = {"trip": "Distance From the Sun", "size": "Size", "drop": "Gravity", "spin": "One Day", "race": "Speed", "light": "Speed of Light", "sky": "In Our Sky"}
WORD_M = {"tons": "Mass at Launch", "load": "Payload to Orbit", "first": "First Flight", "day": "Real Spin", "ly": "Distance", "moid": "Closest Distance", "v": "Orbit Speed", "g": "Gravity", "kg": "Your Weight", "jump": "Jump Height", "heat": "Temperature", "moons": "Moons", "year": "One Year", "esc": "Escape Speed", "rho": "Density", "mass": "Mass", "au": "Distance", "temp": "Star Heat", "holes": "Mass"}


def n(k):
    return A[k]["name"]


def the(k):
    return ("the " if k in ("sun", "moon") else "") + n(k)


def usable(kind, keys, metric=None):
    if kind == "tower":
        v = [D.value(k, metric) for k in keys]
        v = [x for x in v if x is not None]
        return len(v) >= 2 and max(v) - min(v) > .05 * abs(max(v))
    need = {"drop": lambda q: q.get("g") and q["kind"] not in ("star", "hole"), "spin": lambda q: q.get("day") and q["kind"] != "star", "race": lambda q: q.get("v"), "light": lambda q: q.get("au"),
            "sky": lambda q: q["kind"] not in ("star", "hole", "exo") and q["km"] > 2300, "size": lambda q: True}[kind]
    return len([k for k in keys if need(A[k])]) >= {"light": 2, "sky": 1}.get(kind, 2)


from cosmos import deep as DP, more as MO, cosmic as CO  # noqa: E402  (after the lists above: they hold only the famous worlds)


def catalog():
    """-> all topics: key, family, title, hook (first question), big (thumbnail words), keys, first (opening chapter), heroes"""
    out = []

    def put(fam, key, title, hook, big, keys, first, heroes, extra=()):
        out.append(dict(key=f"{fam}|{key}", fam=fam, title=title, hook=hook, big=big, keys=list(keys), first=first, heroes=list(heroes)[:4], extra=list(extra)))

    # 1. size journeys through a group
    J = [("worlds", "Earth vs the Biggest Stars: Planet and Star Size Comparison", "HOW BIG?", [k for k in SOLAR if k not in ("enceladus", "vesta", "tethys", "dione", "rhea")] + ["sun"] + [k for k in STARS if k != "stephenson"], ["uranus", "neptune", "earth", "venus", "mars"]),
         ("all", "Solar System Size Comparison: From Asteroid to Sun", "HOW BIG?", D.SETS["all"] + ["vesta"], ["earth", "neptune", "jupiter", "sun"]), ("stars", "Star Size Comparison: The Sun Is Tiny", "SUN IS TINY", STARS, ["sun", "rigel", "betelgeuse", "stephenson"]),
         ("holes", "Black Hole Size Comparison: From a City to a Monster", "MONSTER SIZE", HOLES, ["ton618", "earth"]), ("exo", "Exoplanet Size Comparison: Strange New Worlds", "STRANGE WORLDS", D.SETS["exo"], ["cancri", "earth", "hd189", "wasp12"]),
         ("moons", "Every Big Moon Compared: From Mimas to Ganymede", "WHICH MOON?", D.SETS["saturnmoons"] + D.SETS["bigmoons"], ["moon", "io", "europa", "titan"]), ("planets", "Planet Size Comparison: Our Small Earth", "EARTH IS SMALL", D.PLANETS + ["sun"], ["earth", "saturn", "jupiter", "sun"]),
         ("everything", "Universe Size Comparison: From the Moon to TON 618", "THE BIGGEST", ["moon", "earth", "jupiter", "proxima", "sun", "sirius", "rigel", "betelgeuse", "stephenson", "m87", "ton618"], ["ton618", "earth"]),
         ("small", "The Smallest Worlds of the Solar System Compared", "SO SMALL", D.SETS["small"] + ["enceladus", "mimas"], ["vesta", "ceres", "pluto", "moon"]), ("saturnmoons", "Saturn's Moons Compared: A Tiny Solar System", "SATURN'S MOONS", D.SETS["saturnmoons"], ["enceladus", "titan", "iapetus", "saturn"]),
         ("jupitermoons", "Jupiter's Moons Compared With Our Moon", "4 NEW MOONS", D.SETS["jupitermoons"], ["io", "europa", "ganymede", "jupiter"])]
    J.insert(0, ("rocks", "Asteroid Size Comparison: From a Human to the Moon", "HOW BIG?", ["astronaut", "chelyabinsk", "iss", "pyramid", "dimorphos", "eiffel", "apophis", "bennu", "didymos", "burj", "ryugu", "toutatis", "everest", "chicxulub", "eros", "ida", "mathilde", "lutetia", "psyche", "hygiea", "pallas", "ceres", "moon"], ["eiffel", "bennu", "chicxulub", "everest"]))
    for k, t, b, keys, h in J:
        put("size", k, t, "How big is it really?", b, keys, ("size", keys, None), h)
    # 2. how big is ONE giant
    for x in ["betelgeuse", "ton618", "vycma", "sirius", "m87", "antares", "woh", "sgra", "rigel", "aldebaran", "stephenson", "polaris", "arcturus", "mucephei", "canopus", "vega", "holm15", "pollux", "oj287", "m31", "cygnus", "gaia3", "proxima", "barnard", "alphacen", "siriusb", "sun", "jupiter", "saturn", "earth"]:
        lad = ["moon", "earth", "jupiter", "sun"] + (["rigel", "betelgeuse"] if A[x]["km"] > 3e9 or A[x]["kind"] == "hole" else [])
        same = [k for k in A if not A[k].get("more") and A[k]["kind"] == A[x]["kind"] and k != x and k not in lad]
        same = sorted(same, key=lambda k: abs(np.log(A[k]["km"] / A[x]["km"])))[:4]
        put("howbig", x, f"The Real Size of {the(x) if x in ('sun', 'moon') else n(x)} in 3D", f"How big is {the(x)}?", "HOW BIG?", dict.fromkeys(lad + same + [x]), ("size", list(dict.fromkeys(lad + same + [x])), None), ["earth" if x != "earth" else "moon", x])
    for x in EXO:
        put("howbig", x, f"{n(x)}: {A[x]['tag'].rstrip('?')} Compared With Our Planets", f"What is {n(x)}?", "NEW WORLD", ["earth", "neptune", "jupiter", x], ("size", ["moon", "mars", "earth", "neptune", "saturn", "jupiter", x], None), ["earth", x])
    # 3. flights through free space: true distances in km
    sun = ["sun"] + sorted([k for k in D.FAR if A[k].get("au")], key=lambda k: D.FAR[k])
    sky = sorted(D.LIGHT, key=lambda k: D.LIGHT[k])
    near, deep = [k for k in sky if D.LIGHT[k] < 1000], [k for k in sky if D.LIGHT[k] >= 1000]
    trips = [("grand", "From the Sun to Other Galaxies: The Real Distance in km", sun + ["proxima", "sirius", "vega", "betelgeuse", "orion", "crab", "sgra", "andromeda", "m87"]),
             ("solar", "A Flight Through the Solar System: The Real Distance in km", sun), ("stars", "From the Sun to the Brightest Stars: The Real Distance in km", ["sun"] + near),
             ("deep", "From Our Nearest Star to Another Galaxy: The Real Distance in km", ["sun", "proxima", "sirius", "vega", "rigel"] + deep), ("holes", "From the Sun to the Nearest Black Holes: The Real Distance in km", ["sun", "earth", "neptune", "pluto", "proxima", "vega", "rigel", "gaia3", "cygnus", "sgra", "m31", "m87"])]
    for a in ("earth", "mars", "jupiter", "saturn", "neptune", "pluto"):
        for b in ("betelgeuse", "orion", "crab", "sgra", "andromeda", "m87", "stephenson", "rigel"):
            way = ["sun"] + [k for k in sun if D.FAR.get(k, 0) >= D.FAR[a]] + [k for k in sky if D.LIGHT[k] <= D.LIGHT[b]]
            trips.append((f"{a}|{b}", f"Past {n(a)} to {the(b) if A[b]['kind'] != 'thing' else 'the ' + n(b)}: The Real Distance From the Sun", way))
    for k, t, keys in trips:
        put("trip", k, t, "How far is it?", "", keys, ("trip", keys, None), ["sgra", "earth", "neptune"] if k == "holes" else list(dict.fromkeys(k.split("|")[::-1] + [q for q in ("jupiter", "earth", "neptune") if q in keys])) if "|" in k else [q for q in (("sgra", "jupiter", "earth", "neptune") if k == "grand" else ("betelgeuse", "sirius", "sun") if k in ("stars", "deep") else ("saturn", "jupiter", "earth", "neptune")) if q in keys])
    # 4. long walks: one number, many worlds
    moons, groups = [k for k in SOLAR if A[k]["kind"] in ("moonlet",) or k in ("moon", "titan")], {}
    groups["all"] = ("Every World of the Solar System", SOLAR)
    groups["moons"] = ("The Moons of the Solar System", moons)
    groups["planets"] = ("Planets and Dwarf Planets", [k for k in SOLAR if k not in moons])
    groups["hard"] = ("Every World With Solid Ground", [k for k in SOLAR if A[k]["kind"] not in ("gas", "ice")])
    groups["far"] = ("Everything Beyond Mars", [k for k in SOLAR if k not in ("mercury", "venus", "earth", "moon", "mars")])
    for m, t in (("g", "{}: The Real Gravity"), ("esc", "{}: The Speed a Rocket Needs to Leave"), ("rho", "{}: From Lightest to Densest"), ("jump", "{}: Your Real Jump Height"), ("kg", "{}: Your Real Weight"), ("heat", "{}: The Real Temperature"), ("v", "{}: The Real Orbit Speed"), ("year", "{}: The Real Length of a Year"), ("mass", "{}: The Real Mass")):
        for g, (name, keys) in groups.items():
            v = [k for k in keys if D.value(k, m) is not None]
            if len(v) >= 10 and not (g == "far" and len(v) == len([k for k in moons if D.value(k, m) is not None])):
                top = sorted(v, key=lambda k: -D.value(k, m))
                put("walk", f"{m}|{g}", t.format(name), D.METRIC[m][1], "", v, ("walk", v, m), [top[0]] + [k for k in ("earth", "jupiter", "saturn", "moon", "titan", "io") if k in v and k != top[0]][:3])
    v = [k for k in STARS if A[k].get("temp")]
    put("walk", "temp|stars", "Stars From Cool Red to Hot Blue: The Real Temperature", "How hot is a star?", "", v, ("walk", v, "temp"), ["rigel", "betelgeuse", "sun", "vega"])
    # 5. other worlds in place of the Moon, over the sea
    W = sorted([k for k in SOLAR if A[k]["km"] > 1000 and k != "moon"], key=lambda k: A[k]["km"])
    for k, t, keys in (("planets", "The 8 Planets in Place of Our Moon: The Real Size in the Sky", ["titan", "ganymede"] + D.PLANETS), ("all", "20 Worlds in Place of Our Moon: The Real Size in the Sky", W[-19:]), ("moons", "The Largest Moons in Place of Ours, Then Jupiter", sorted([q for q in moons if A[q]["km"] > 1000], key=lambda q: A[q]["km"]) + ["jupiter"])):
        put("sky", k, t, "What is it like?", "", keys, ("sky", ["moon"] + [q for q in keys if q != "moon"], None), ["jupiter", "saturn", "earth", "neptune"] if k != "moons" else ["jupiter", "titan", "ganymede", "io"])
    # 6. light on its way
    keys = [k for k in SOLAR if A[k].get("au")]
    put("light", "all", "Travel at the Speed of Light Through the Solar System", "How long does light need?", "", keys, ("light", keys, None), ["sun", "jupiter", "earth", "saturn"])
    # 7. two giants
    for P, w in ((STARS, "Star"), (HOLES, "Black Hole")):
        for a, b in itertools.combinations(P, 2):
            a, b = sorted((a, b), key=lambda k: -A[k]["km"])
            mid = sorted([k for k in P if A[b]["km"] < A[k]["km"] < A[a]["km"]], key=lambda k: A[k]["km"])
            put("bigduel", f"{a}|{b}", f"{n(a)} vs {n(b)}: {w} Size Comparison", f"{n(a)} or {n(b)}?", "VS", [a, b, "sun"] if w == "Star" else [a, b], ("size", list(dict.fromkeys((["earth", "sun"] if w == "Star" else ["earth"]) + [b] + mid[::max(1, len(mid) // 3)] + [a])), None), [b, a])
    for a in ("earth", "jupiter", "mars", "neptune", "venus", "saturn"):
        for b in EXO:
            put("exoduel", f"{a}|{b}", f"{n(a)} vs {n(b)}: Our World and a Strange One" if a == "earth" else f"{n(a)} vs {n(b)}: The True Size in 3D", f"{n(a)} or {n(b)}?", "VS", [a, b, "earth"] if a != "earth" else [a, b, "jupiter"], ("size", list(dict.fromkeys(["moon", "earth", "neptune", "jupiter", a, b])), None), [a, b])
    from cosmos import worlds as WO
    del WO                                                   # (worlds.py: videos about one single world. The user wants many worlds in every video, 2027-01-01)
    for w, fam, key, t, keys, h in MO.ideas():               # thousands of real worlds from the NASA tables
        v = MO.metric(key)                                   # the number under the names, if it is not the size
        put(fam, key.split("|", 1)[1], t, "How big is it really?", "", keys, ("walk" if v else "size", keys, v), h)
        out[-1]["weight"] = w
    for fam, key, t, keys, m, h in CO.ideas() + DP.ideas():               # rockets, spacecraft, galaxies, black holes
        put(fam, key, t, "How big is it really?", "", keys, ("walk" if m else "size", keys, m), h)
    # 8. long ways from small to large
    J = sorted(set(TH.LADDER) | set(SOLAR) | {"sun"} | set(STARS) | set(HOLES), key=lambda k: A[k]["km"])
    whole = [("grand", "From a Proton to the Universe: The True Size of Everything", "proton", "universe"), ("human", "From an Astronaut to the Universe: True Size in 3D", "astronaut", "universe"), ("earth", "From Earth to the Edge of the Universe: True Size in 3D", "earth", "universe"),
             ("life", "From DNA to the Sun: The True Size of Things", "dna", "sun"), ("atom", "From an Atom to the Milky Way: A Journey Through Size", "hydrogen", "milkyway")]

    def way(k, t, L):
        love = [q for q in TH.LADDER if q in L]              # the famous things are always there
        put("journey", k, t, "The true size of things", "", L, ("size", L, None), [L[0], love[len(love) // 3], love[2 * len(love) // 3], L[-1]])
    for k, t, a, b in whole:
        way(k, t, J[J.index(a):J.index(b) + 1])
    T = ("From {} to {}: The True Size in 3D", "{} to {}: A Journey Through Size", "How Small, How Big: {} to {}")
    for i, a in enumerate(J):
        for j in range(i + 31, len(J)):
            if (i * 7 + j * 3) % 4 == 0 and not any(a == w[2] and J[j] == w[3] for w in whole):
                way(f"{a}|{J[j]}", T[(i + j // 4) % 3].format(n(a), n(J[j])), J[i:j + 1])
    return out


_ORDER = None
DIFFERENT = 0
NASA = ("universe", "nebula", "cluster", "rocket", "craft", "galaxy", "blackhole", "sys", "exo", "found", "star", "near", "ast", "comet", "moons")


# the strongest and best known ideas open the plan: every week something different
FIRST = ["universe|all", "nebula|all", "size|worlds", "universe|deep", "blackhole|all|km", "universe|stars", "universe|colors", "size|stars", "cluster|all", "universe|holes", "galaxy|all|km", "nebula|dead", "universe|earth", "size|all", "nebula|born",
         "blackhole|star|km", "universe|home", "moons|Jupiter|km", "galaxy|spiral|km", "sys|TRAPPIST-1|km", "blackhole|giant|km", "nebula|far", "trip|solar", "size|rocks", "walk|v|all", "galaxy|near|km", "journey|grand", "sky|planets", "rocket|all|km",
         "moons|all|km", "walk|heat|all", "size|holes", "galaxy|messier|km", "exo|temp|85", "walk|g|all", "blackhole|small|km", "journey|earth", "galaxy|odd|km", "craft|all|km", "near|km|0", "light|all", "moons|Saturn|km", "trip|stars", "size|everything",
         "walk|year|all", "galaxy|all|ly", "exo|km|89", "comet|km|0", "blackhole|all|suns", "size|moons", "walk|kg|all", "ast|km|4", "walk|esc|planets", "rocket|big|km", "rocket|us|km", "rocket|all|tons", "rocket|new|km", "rocket|all|load", "rocket|world|km"]


def order():
    """the plan: families take turns, famous names first"""
    global _ORDER
    if _ORDER is None:
        rng, F = random.Random(2027), {}
        every, by, rest = catalog(), {}, []
        every.sort(key=lambda v: (v.get("weight", 1), v["fam"] != "size"))
        for v in every:                                      # really different videos first: never more than 60 % the same worlds with the same number
            s, q = set(v["first"][1]), by.setdefault((v["first"][0], v["first"][2]), [])
            if v.get("weight", 1) < 3 and all(len(s & k) <= .6 * len(s | k) for k in q):
                q.append(s)
                F.setdefault(v["fam"], []).append(v)
            else:
                rest.append(v)
        head, F["journey"] = F.get("journey", [])[:5], F.get("journey", [])[5:]
        for q in ("bigduel", "exoduel", "trip", "walk", "journey", "sys", "found"):
            rng.shuffle(F.get(q, []))
        F["journey"] = head + F["journey"]
        tot, _ORDER, last = {k: len(v) for k, v in F.items()}, [], []
        cap = {"trip": -.35, "journey": -.3, "walk": -.25, "size": .0, "sky": .1, "howbig": .05, "light": .2, "bigduel": .3, "exoduel": .35}
        while any(F.values()):
            c = [k for k in F if F[k] and k not in last[-3:]] or [k for k in F if F[k]]
            k = min(c, key=lambda k: ((tot[k] - len(F[k]) + .5 + cap.get(k, .2)) / min(tot[k], 60), k))
            _ORDER.append(F[k].pop(0))
            last.append(k)
        global DIFFERENT
        DIFFERENT = len(_ORDER)
        _ORDER.sort(key=lambda v: FIRST.index(v["key"]) if v["key"] in FIRST else 99)
        rng.shuffle(rest)
        _ORDER += sorted(rest, key=lambda v: v.get("weight", 1) == 3)              # the reserve: other titles and worlds, but close to a video that was there before
    return _ORDER


HINT = {"universe": "universe size comparison planets stars galaxies galaxy nebula everything whole supercluster biggest", "nebula": "nebula nebulae clouds orion helix stars born pillars", "cluster": "cluster clusters supercluster laniakea virgo", "rocket": "rocket rockets starship falcon saturn launch nasa spacex height", "craft": "spacecraft satellite station telescope rover lander shuttle capsule", "galaxy": "galaxy galaxies milky way andromeda universe", "blackhole": "black hole holes monster ton 618 massive",
        "sys": "planets system exoplanet kepler trappist worlds star alien", "exo": "exoplanet planets other stars hottest largest smallest", "found": "new planets discovered found exoplanet year", "star": "stars size largest smallest",
        "near": "asteroid asteroids near earth dangerous hit impact", "ast": "asteroid belt asteroids largest", "comet": "comet comets halley", "moons": "moons moon jupiter saturn uranus neptune",
        "show": "planets planet size speed movement gravity rotation spin comparison solar system real",
        "close": "flight around planet moon facts close jupiter saturn mars", "deep": "center inside core journey deep layers earth interior cut", "stand": "standing surface view from sky sun seen land other planet",
        "journey": "atom atoms molecule cell virus dna universe everything smallest largest scale journey from to size comparison true", "size": "size comparison biggest scale", "howbig": "how big giant star black hole", "walk": "gravity weight temperature heavy density hot speed orbit mass year", "light": "speed light sun",
        "trip": "distance far flight travel through solar system stars galaxy nearest", "sky": "replaced moon what if close sky", "bigduel": "vs star stars black hole", "exoduel": "vs exoplanet exoplanets alien"}


def pick(rng, memory=(), topic=None, text=""):
    """the next idea of the plan; a link chooses the kind of the next idea"""
    L = order()
    if topic:
        return next(v for v in L if v["key"] == topic)
    done = set(memory)
    free = [v for v in L if v["key"] not in done] or L
    if text:
        w = set("".join(c if c.isalnum() else " " for c in text.split("\n")[0].lower()).split())
        noun = {"universe": {"universe", "supercluster"}, "nebula": {"nebula", "nebulae", "nebulas"}, "rocket": {"rocket", "rockets", "starship"}, "craft": {"spacecraft", "spaceship", "satellite", "satellites"}, "galaxy": {"galaxy", "galaxies"}, "blackhole": {"hole", "holes", "blackhole", "blackholes"}}
        near = [(6 * bool(w & noun.get(v["fam"], set())) + len(w & set(HINT[v["fam"]].split())) * 2 + sum(1 for k in v["keys"] if n(k).lower().split()[0] in w) + len(w & set(v["title"].lower().replace(":", "").split())), -i) for i, v in enumerate(free)]
        s, i = max(near)
        if s >= 2:
            return free[-i]
    return free[0]


def mixed(pool):
    """never two towers one after the other"""
    a, b, out = [c for c in pool if c[0] != "tower"], [c for c in pool if c[0] == "tower"], []
    while a or b:
        if a:
            out.append(a.pop(0))
        if b:
            out.append(b.pop(0))
    return out


GREY = {"enceladus", "vesta", "tethys", "dione", "rhea"}        # small grey moons: a row of them looks all the same


def fill(keys, k, rng):
    """more steps between the heroes of a size video, until it is long enough: the ends stay. Only worlds, stars and black holes: what the title promises"""
    k = min(k, 41)
    L = sorted(dict.fromkeys(keys), key=lambda q: A[q]["km"])
    a, b = L[0], L[-1]
    every = sorted((set(SOLAR) - GREY) | {"sun"} | set(STARS) | (set(HOLES) if any(A[q]["kind"] == "hole" for q in L) else set()), key=lambda q: A[q]["km"])
    more = [q for q in every if A[a]["km"] < A[q]["km"] < A[b]["km"] and q not in L]
    if len(L) + len(more) < k:                               # start smaller
        low = [q for q in reversed(sorted(set(SOLAR) - GREY, key=lambda q: A[q]["km"])) if A[q]["km"] < A[a]["km"]]
        L += low[:k - len(L) - len(more)]
    if len(L) < k:
        L += rng.sample(more, min(len(more), k - len(L)))
    return sorted(dict.fromkeys(L), key=lambda q: A[q]["km"])


def chapters(v, minutes, rng):
    """one video = one scene from the first to the last second (the user's rule): as many worlds as fit, each with enough time"""
    kind, L, m = v["first"]
    if kind == "show":
        sc = S.make(kind, L, "classic", "", random.Random(1), m, 4.0)
        n_ = sum(len(s.keys) for s in sc.sub)
        leg = round(min(5.6, max(3.3, 4.0 + (minutes * 60 - sc.frames / S.FPS) / n_)), 2)
        return [dict(kind=kind, keys=L, metric=m, leg=leg, ask=v["title"].split(":")[0], seed=rng.randrange(10 ** 6))]
    if kind in ("close", "deep", "stand"):
        sc = S.make(kind, L, "classic", "", random.Random(1))
        n_ = len(sc.marks())
        lo, hi = {"close": (9.0, 14.0), "deep": (7.0, 12.0), "stand": (7.5, 11.5)}[kind]
        leg = round(min(hi, max(lo, sc.leg + (minutes * 60 - 5 - sc.frames / S.FPS) / n_)), 2)
        return [dict(kind=kind, keys=L, metric=None, leg=leg, ask=v["title"].split(":")[0], seed=rng.randrange(10 ** 6))]
    sec, best, slow = minutes * 60 - 5, {"size": 7.0 if v["key"] == "size|worlds" else 5.0, "trip": 6.6, "sky": 7.0, "walk": 5.0, "light": 4.6}[kind], {"size": 12.5, "trip": 8.4, "sky": 9.0, "walk": 12.5, "light": 8.0}[kind]
    if v["fam"] in ("rocket", "blackhole", "galaxy", "nebula", "cluster") and minutes > 8.3:      # only the best ones, a little over 8 minutes: from 8 minutes on a video may have advertisements in the middle
        sec, best = 8.3 * 60 - 50, 10.1
    if kind in ("size", "walk") and len(set(L)) > 14:        # nobody waits: about 9 seconds for one thing, and a little over 8 minutes instead of 10
        slow = 10.8 if v["key"] == "size|worlds" or v["fam"] in ("universe", "nebula", "cluster") else 9.6
        if minutes > 8.3:
            sec = min(sec, 8.3 * 60 - 50)
            best = min(best, 8.8)
    if kind in ("size", "walk") and not any(A[q]["kind"] == "thing" and (A[q].get("make") or A[q].get("tall")) and q != "solar" for q in L):      # open space: about 5 seconds to look at a thing, then the flight to the next one
        slow, best = min(slow, 9.0 if len(set(L)) > 14 else 11.5), min(best, 7.4)
        if minutes > 8.3 and len(set(L)) > 14:
            sec = 8.35 * 60 - 22
    k = max(7, int(sec / best))
    L = list(dict.fromkeys(L))
    if kind == "size":
        if v["fam"] not in ("journey",) + NASA and v["key"] not in ("size|worlds", "size|rocks"):
            L = fill(L, k, rng)
        if len(L) > k:
            must = {L[0], L[-1]} | set(v["heroes"] if v["fam"] != "journey" else ())
            if v["key"] == "blackhole|all|km":               # the way from the small to the giant ones has no empty step
                must |= {"bgw231123", "earth", "jupiter", "sun", "sgra"}
            if v["key"] == "size|worlds":                    # nobody may miss these
                must |= {"moon", "pluto", "titan", "mercury", "saturn", "jupiter", "sun", "sirius", "betelgeuse", "io", "europa"}
                if k < 24:                                   # short: as many stars as planets, so that the end is never empty
                    must = {"pluto", "moon", "mercury", "mars", "earth", "neptune", "saturn", "jupiter", "proxima", "sun", "sirius", "pollux", "arcturus", "rigel", "deneb", "mira", "antares", "betelgeuse", L[-1]}
            if v["fam"] in ("rocket", "blackhole", "galaxy"):        # famous first
                must |= set([q for q in BEST if q in L][:max(0, k - len(must))])
            love = [q for q in (TH.LADDER if v["fam"] == "journey" else L) if q in L and q not in must]          # first the famous things, then as many others as fit
            r = k - len(must)
            if len(love) >= r:
                take = {love[round(i * (len(love) - 1) / max(1, r - 1))] for i in range(r)} | must
            else:
                more = [q for q in L if q not in love and q not in must]
                take = set(love) | must | set(rng.sample(more, min(len(more), r - len(love))))
            L = [q for q in L if q in take]
    elif len(L) > k:
        must = [L[0], L[-1]] + [q for q in v["heroes"] if q in L]
        rest = [q for q in L if q not in must]
        r = max(0, k - len(set(must)))
        take = set(must) | {rest[round(i * (len(rest) - 1) / max(1, r - 1))] for i in range(r)}
        L = [q for q in L if q in take]
    leg = round(min(slow, max(best, sec / len(L))), 2)
    return [dict(kind=kind, keys=L, metric=m, leg=leg, ask=WORD_M[m] if m else WORD[kind] if kind != "size" else "", seed=rng.randrange(10 ** 6))]


HUES = (7, 0, 8, 6, 9, 10, 11)                               # blue, red, deep blue, cyan, violet, magenta, rose: colours of space, no green, brown or yellow


def new_look(rng, last=(), force=None):
    """colours of floor, light and words: never like one of the last 12 videos"""
    for _ in range(60):
        if force:
            h = HUES[force[0] % len(HUES)]
            i = f"{h}-{force[1]}"
            style = force[1]
            break
        h, style = rng.choice(HUES), rng.choice(("deep", "glass", "soft", "bright"))
        i = f"{h}-{style}"
        if i not in last and h not in [int(x.split("-")[0]) for x in last[-4:]]:
            break
    c = lambda s, v: colorsys.hsv_to_rgb(h / 12, s, v)                                                         # noqa: E731
    f = {"deep": c(.75, .030), "glass": c(.5, .007), "soft": c(.50, .022), "bright": c(.80, .045)}[style]
    a = c(.55, 1.0)
    g = {"deep": c(.8, .013), "glass": (0, 0, 0), "soft": c(.6, .007), "bright": c(.85, .018)}[style]
    return dict(id=i, floorcol=f, mirror={"deep": .44, "glass": .55, "soft": .38, "bright": .40}[style], accent=[int(255 * x) for x in a], glow=g, sun=(1, .97, .92))


def _save(im, path):
    for q in (93, 88, 82, 74):                               # YouTube takes 2 MB at most
        cv2.imwrite(path, im[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, q])
        if os.path.getsize(path) < 1.9e6:
            break
    return path


def _photo(P, path, W, H):
    """for the videos about one place: the strongest view itself, the name and the number in thin white"""
    from cosmos import words as T, worlds as WO
    c = P["chapters"][0]
    sc = S.make(c["kind"], c["keys"], P["look"], "", random.Random(c["seed"]), None, c["leg"])
    M, k = R.Maps([A[q]["tex"] for q in dict.fromkeys(sc.keys)] + ["sun", "ring"]), sc.keys[0]
    N = []                                                   # (text, number, x, y, height)
    if c["kind"] == "stand":
        best = max((s[2] * (.35 if s[0] == "sun" else 1), i, j) for i, q in enumerate(sc.sub) if hasattr(q, "sky") for j, s in enumerate(q.sky))
        q, j = sc.sub[best[1]], best[2]
        F = q.frame((q.go[j][0] + q.go[j][1] + .5) * S.FPS)
        m = q.sky[j]
        fov = float(np.clip(m[2] * 3.3, 6, 62))
        el = q.h[j] - fov * .10
        x, y = math.radians(q.az[j] + fov * .36), math.radians(el)
        F["cam"] = dict(pos=(0, 0, 3.4), look=(40 * math.sin(x) * math.cos(y), 40 * math.cos(x) * math.cos(y), 3.4 + 40 * math.sin(y)), fov=fov)
        N.append((n(m[0]), "from " + the(q.key), W * .74, H * .20, H * .085))
        N.append((D.number_km(m[1]), "", W * .74, H * .36, H * .050))
    elif c["kind"] == "deep":
        F = sc.frame(0)
        q_ = sc.sub[0]
        F["cam"] = dict(pos=(1.25, -2.55, .80), look=(.62, 0, -.02), fov=44)
        L = [x for x in q_.q["layers"]][::-1]
        N.append(("Center", q_.q["end"], W * .80, H * .10, H * .052))
        for i, x in enumerate(L[:4]):
            if x[2]:
                N.append((x[0], x[2], W * .80, H * (.27 + .17 * i), H * .052))
    else:
        F = sc.frame(0)
        w = S.reach(k) ** .8
        F["cam"] = dict(pos=(-.5 * w, -2.5 * w, .55 * w), look=(.78 * w, 0, 0), fov=42)
        N.append((n(k), "", W * .78, H * .12, H * .100))
        for i, (a, b) in enumerate([q for q in sc.facts if q[0] in ("Size", "From the Sun", "From its planet", "Speed", "Temperature")][:4]):
            N.append((a, b, W * .78, H * (.34 + .155 * i), H * .046))
    im = R.develop(R.picture(F, M, W, H, 14), 1.08, .09, .12)
    for a, b, x, y, z in N:
        x = min(x, W - max(T.width(a, z, 560), T.width(b, z * .62, 540)) / 2 - H * .03)
        T.put(im, T.text(a, z, (255, 255, 255), 560), x, y)
        if b:
            T.put(im, T.text(b, z * .62, (246, 247, 250), 540), x, y + z * 1.2)
    return _save(im, path)


def thumbnail(P, path, W=2560, H=1440):
    """a black mirror stage: giants cut by the corners, in front a row of worlds with their names, from large to tiny. Every topic has its own giants, row and side"""
    from cosmos import words as T
    h = [k for k in dict.fromkeys(P["heroes"])]
    if P["chapters"][0]["kind"] in ("close", "deep", "stand"):
        return _photo(P, path, W, H)
    fam, seed, L, km = P["topic"].split("|")[0], P["seed"], P["look"], lambda k: A[k]["km"]
    rng, s = random.Random(seed), 1 if seed % 2 else -1     # s = side of the fiery corner
    stars, holes = [k for k in h if A[k]["kind"] == "star"], [k for k in h if A[k]["kind"] == "hole"]
    tilt = lambda k, a=1: dict(tilt=17, lean=12 * a) if k == "saturn" else {}                                  # noqa: E731
    env = dict(floorcol=(.013, .013, .014), mirror=.46, glow=(0, 0, 0), suncol=(1, .97, .93), stars=.16, sky=.10, sun=1.75, turn=rng.uniform(0, 6), light=(-.42 * s, -.85, .36), fade=60.0, time=rng.uniform(0, 50))
    orbit = lambda k: k == "sun" or A[k].get("au") or k in D.LIGHT                                             # noqa: E731
    def num(k):                                              # the same number as in the video; nothing if it is not known
        if fam == "trip":
            return number(P["chapters"][0], k) if orbit(k) else ""
        if P["chapters"][0]["kind"] == "walk":
            return number(P["chapters"][0], k) if value(k, metric) is not None else ""
        return D.big(A[k])

    tiny = []
    line, metric = [], P["chapters"][0].get("metric")
    cam, B, N, names = dict(pos=(0, -9.5, 1.45), look=(0, 0, 1.85), fov=34), [], [], []
    if fam == "journey":                                   # three famous things in front, the largest one behind them in the corner, a row of small ones
        boxes, every = [], P["chapters"][0]["keys"]
        love = ["earth", "astronaut", "dna", "virus", "sun", "saturn5", "eiffel", "blood", "jupiter", "bucky", "milkyway", "burj", "hydrogen", "iss", "snow", "phage", "everest", "pyramid", "betelgeuse", "moon", "saturn", "football", "diamond", "pollen", "mars", "water"]
        big, rest = every[-1], [k for k in every[:-1]]
        love = sorted([k for k in love if k in rest], key=lambda k: (love.index(k) + rng.uniform(0, 7)))
        part = [[k for k in love if i * len(rest) <= rest.index(k) * 3 < (i + 1) * len(rest)] for i in range(3)]
        row = [(p or [rest[min(len(rest) - 1, int((i + .5) * len(rest) / 3))]])[0] for i, p in enumerate(part)]
        q = 3.9 / max(1.0, .85 * A[big].get("wide", 1.0))
        floor = A[big]["kind"] == "thing" and (A[big]["make"] or A[big]["tall"])       # towers and mountains stand, worlds float
        B.append(S.body(big, (s * 4.9 if floor else s * 5.3, 7.0, q * .93 if floor else 5.0), q * .93 if floor else q, 150, **(dict(tilt=18, lean=s * 14) if big == "saturn" else {})))
        for k, x, r in zip(row, (-3.75, -1.55, 1.35), (.74, .98, 1.22)):
            r = r / max(1.0, .62 * S.see(k), .8 * A[k].get("wide", 1.0), 1.5 if k == "saturn" else 1.0)
            B.append(S.body(k, (s * x, -.2, r), r, 215 if k == "earth" else 30, **tilt(k)))
            N.append((k, (s * x, -.2, r * (S.tip(k) if A[k]["kind"] == "thing" else 2.12)), 1.0))
        line = [k for k in rest if k not in row]
        line = [line[round(i * (len(line) - 1) / 6)] for i in range(7)] if len(line) > 7 else line
        for i, k in enumerate(line):
            q = (.12 + .014 * i) / max(1.0, S.see(k), A[k].get("wide", 1.0) * .8)
            B.append(S.body(k, (s * (-2.55 + .60 * i), -3.0, q), q, 215 if k == "earth" else 60))
        h, keys = row, list(dict.fromkeys(row + line + [big]))
        names.append((n(big), D.big(A[big]), W * (.5 + .27 * s), H * .055, H * .062))
    elif fam in ("universe", "nebula", "cluster"):           # the ladder itself: from the small Earth to the giant that the picture cannot hold
        boxes, K = [], P["chapters"][0]["keys"]
        want = [("earth", "moon"), ("saturn", "jupiter", "neptune"), ("sun",), ("ton618", "sgra", "betelgeuse"), ("helix", "pillars", "crabneb"), ("andromeda", "milkyway", "gm51", "tarantula")]
        if P["topic"] in ("universe|all", "universe|home", "universe|earth"):
            want = [("earth",), ("saturn", "jupiter"), ("sun",), ("helix", "pleiades") if P["topic"] != "universe|earth" else ("orionneb",), ("andromeda", "milkyway"), ("universe",)]
        if fam == "nebula" or "helix" not in K and "earth" not in K:
            want = [("sun", "earth"), ("betelgeuse", "ton618"), ("ring", "catseye", "helix"), ("helix", "crabneb"), ("pillars", "eagle"), ("carina", "orionneb", "tarantula")]
        if fam == "cluster" or P["topic"] == "universe|deep":
            want = [("sun", "pleiades", "orionneb"), ("helix", "omegacen"), ("carina", "tarantula"), ("gm51", "milkyway"), ("andromeda", "gm101"), ("universe", "laniakea")]
        row = []
        for w in want:
            k = next((q for q in w if q in K and q not in row), None)
            row += [k] if k else []
        row.sort(key=km)
        rad = [.17, .30, .47, .70, 1.02, 2.35][-len(row):]
        x = 5.15 - .62 * rad[-1]
        place_ = []
        for k, r in zip(reversed(row), reversed(rad)):
            hole = A[k]["kind"] == "hole"
            g = r * (.29 if hole else .62 if k == "saturn" else 1.0)
            place_.append((k, x * s, g, r))
            i = len(place_)
            x -= r * (1.30 if hole else 1.16 if k == "saturn" else 1.0) + (rad[-1 - i] * 1.12 if i < len(row) else 0) + .06
        for k, px, g, r in place_:
            z, y_ = 1.62 - (.18 if r > 2 else 0), 0.0
            if any(A[q]["kind"] == "hole" for q in row) and A[k]["kind"] != "hole" and r < 2:       # a black hole bends the light around it: the others stand in front of that place
                px, g, r, z, y_ = px * .832, g * .832, r * .832, 1.45 + (z - 1.45) * .832, -1.6
            B.append(S.body(k, (px, y_, z), g, 215 if k == "earth" else 40, **tilt(k, s)))
            if r > 2:
                names.append((n(k), D.big(A[k]), W * (.5 + .20 * s), H * .060, H * .092))
            else:
                N.append((k, (px, y_, z + max(r * 1.06, g * (3.0 if hole else 1.0))), .45 if r > .25 else .3))
        h, keys = row, row
    elif fam in ("galaxy", "blackhole"):                     # the largest one fills the back, the others stand in front: only things of this video
        boxes, big = [], max(h, key=km)
        row = sorted([k for k in h if k != big], key=km, reverse=True)[:3]
        hole = A[big]["kind"] == "hole"
        alone = hole and all(A[k]["kind"] == "hole" for k in row)
        if alone:                                            # only black holes: side by side, so that their discs never cut each other
            for k, x, q in zip([big] + row, (-2.75, 2.05, 4.35), (.50, .25, .105)):
                B.append(S.body(k, (s * x, -.2, q * 3.0), q, 0))
                N.append((k, (s * x, -.2, q * 6.5), .80 if k == big else .60 if q > .2 else .46))
            row = row[:2]
        else:
            B.append(S.body(big, (s * 2.9, 20.0, 6.6), 1.75, 0) if hole else S.body(big, (s * 4.3, 9.0, 5.1), 5.4, 40))
        for k, x, r in zip([] if alone else row, (-3.15, -.35, 2.35) if not hole else (-3.15, -.55, 1.95), (1.35, 1.15, 1.0) if not hole else (1.15, .90, .70)):
            a = A[k]["kind"] == "hole"
            q = r * (.46 if a else 1.0)
            z = q * 2.7 if a else r
            B.append(S.body(k, (s * x, -.2, z), q, 215 if k == "earth" else 40))
            N.append((k, (s * x, -.2, z + (q * 2.75 if a else r * (1.10 if A[k]["kind"] != "thing" else .80))), .45))
        if not alone:
            N.append((big, (1.9 * s, 12.0, -99), 0))
        keys = row + [big]
    else:
        boxes = []
        rest = [k for k in h if k not in holes]
        giant2 = None
        if holes:
            b = max(holes, key=km)
            B.append(S.body(b, (2.6 * s, 20.0, 6.6), 1.75, 0))
            N.append((b, (1.9 * s, 12.0, -99), 0))
            corner = None
            rest = [k for k in holes if k != b][:0] + [k for k in rest]
            row = list(dict.fromkeys(rest + ["earth", "neptune", "jupiter", "mars", "venus" if fam == "trip" else "moon"]))[:5]
            row.sort(key=km, reverse=True)
        else:
            corner = max(stars, key=km) if stars else "earth" if fam in ("rocket", "craft") else "sun"
            big = [k for k in rest if k != corner and A[k]["kind"] != "star" and km(k) > 60000]
            giant2 = max(big, key=km) if big else None
            rest = [k for k in rest if k not in (corner, giant2)]
            if giant2 is None and not stars:                 # a giant in the other corner that is really larger than the heroes
                giant2 = "moon" if fam in ("rocket", "craft") or fam == "size" and "burj" in P["chapters"][0]["keys"] else rng.choice(("saturn", "saturn", "jupiter"))
            if len(stars) == 1 and corner != "sun":
                row = list(dict.fromkeys(rest + ["sun", "jupiter", "earth"]))
            elif len(stars) > 1:
                row = rest + ["sun"] * ("sun" not in h)      # only stars stand next to stars
            else:
                small = [k for k in ("neptune", "uranus", "earth", "venus", "mars", "ganymede", "titan", "mercury", "callisto", "io", "moon", "europa", "triton", "pluto", "ceres") if k not in rest and km(k) < 1.02 * max([km(r) for r in rest] or [6e4])]
                row = rest + small[:max(0, 2 - len(rest))]
                line = sorted([k for k in small if k not in row and km(k) < min(km(q) for q in row)], key=km, reverse=True)[:8]
            row = sorted(dict.fromkeys(row), key=km, reverse=True)
            r = 6.3
            pair = corner == "sun" and {"uranus", "neptune"} <= set(row) and not line == []
            if pair:                                         # two ice giants in front, Saturn with its whole ring in the other corner, and a long row of small worlds that grows to the Earth
                giant2 = None
                B.append(S.body("saturn", (s * 9.1, 9.0, 4.9), 2.6, 150, tilt=21, lean=s * 15))
                line = sorted([k for k in SOLAR if km(k) < 7000], key=km)
            B.append(S.body(corner, (-s * 9.3, 6.6, 8.3), r, 40 if corner != "earth" else 185))
            if giant2:
                q = 2.9 if giant2 == "saturn" else 4.4
                B.append(S.body(giant2, (s * (7.7 if giant2 == "saturn" else 9.4), 7.5, 5.9 if giant2 == "saturn" else 6.3), q, 150, **(dict(tilt=24, lean=s * 17) if giant2 == "saturn" else {})))
        keys = [k for k in row]
        if not holes and pair:
            for k, x, y, r in (("uranus", -2.55, .3, 1.02), ("neptune", .15, .1, 1.08), ("earth", 2.12, -.7, .42), ("venus", 3.24, -.7, .40)):
                B.append(S.body(k, (s * x, y, r), r, 215 if k == "earth" else 70, **({"tilt": 8} if k == "uranus" else {})))
                N.append((k, (s * x, y, r * 2.12), r))
            x = 1.62
            small_ = []
            for k in reversed(line):                         # from Mars down to the smallest moon
                r = .150 * (km(k) / km(line[-1])) ** .62
                x -= r + .05
                B.append(S.body(k, (s * x, -1.45, r), r, 90))
                small_.append((k, (s * x, -1.45, r * 2.3), r))
                x -= r + .05
            tiny = small_
            keys, row, line = keys + line + ["saturn"], [], []
        top = km(row[0]) if row else 1
        R1 = 1.25
        rad = [] if not row else [float(max(.30, R1 * (km(k) / top) ** (.62 if km(row[-1]) * 30 > top else .36))) * (.72 if k == "saturn" else 1) for k in row]
        gap = lambda r: .16 + .26 * r                                                                         # noqa: E731
        wide = sum(2 * r + gap(r) * (2.2 if k in ("saturn", "uranus") else 1) for k, r in zip(row, rad))
        f = min(1.0, 7.4 / max(wide, .1))
        x = -s * min(4.0, wide * f / 2 + (.9 if len(row) < 3 else .3))                # the largest stands on the side of the Sun, the small ones run to the other side
        for k, r in zip(row, rad):
            r *= f
            g = gap(r) * (2.2 if k in ("saturn", "uranus") else 1) * f
            x += s * (r + g / 2)
            B.append(S.body(k, (x, -.2, r * (1.1 if k == "saturn" else 1)), r, 215 if k == "earth" else 60 + 40 * len(N), **tilt(k)))
            N.append((k, (x, -.2, r * 2.12), r))
            x += s * (r + g / 2)
        small_ = [k for k in P["chapters"][0]["keys"] if k in TH.ROCK and k not in row] if fam == "size" and "burj" in P["chapters"][0]["keys"] else []
        if small_:                                           # a row of real asteroids in front, each a little larger
            small_, x = small_[:9], -3.3
            for i, k in enumerate(small_):
                r = .085 + .013 * i
                x += r + .07
                B.append(S.body(k, (s * x, -2.3, r), r, 40 + 50 * i))
                tiny.append((k, (s * x, -2.3, r * 2.5), r))
                x += r + .07
        if line:                                             # the small worlds stand in front, each one smaller than the one before
            m = [float(.20 * (km(k) / km(line[0])) ** .55) for k in line]
            x = s * max(.95, s * x * .74 + .12)
            for k, r in zip(line, m):
                x += s * (r + .05)
                B.append(S.body(k, (x, -2.7, r), r, 215 if k == "earth" else 90))
                N.append((k, (x, -2.7, r * 2.15), r))
                x += s * (r + .05)
            keys += line
        for k, sd, yy in ((corner, -s, .07), (giant2, s, .57)):      # a giant in the corner has a name when the video is about it
            if k in h:
                names.append((n(k), num(k), W * (.5 + .36 * sd), H * yy, H * .062))
    if fam in ("galaxy", "blackhole", "universe", "nebula", "cluster") or fam == "size" and not any(A[k].get("tall") for k in P["chapters"][0]["keys"]):      # open space, as in the video
        env.update(floor=0, sky=1.15, stars=.8)
        B.append(("light", dict(kind="haze", seed=seed % 1000, time=0, color=(.022, .034, .11), color2=(.060, .016, .046))))
    F = dict(balls=B, boxes=boxes, cam=cam, env=env)
    M = R.Maps([A[k]["tex"] for k in h + keys] + ["sun", "jupiter", "saturn", "ring", "moon", "earth"])
    im = R.develop(R.picture(F, M, W, H, 14), 1.08, .09, .12)
    C, done = R.camera(cam), []
    for k, p, r in N:
        if not r:
            names.append((n(k), num(k), W * (.5 + .16 * s), H * .055, H * .070))
            continue
        px, py, u = R.project(C, p, W, H)
        z = min(H * .068, max(0, r * u * .36)) if k in h or r > .5 else r * u * .36
        if k in h:
            z = max(z, H * .034)
        if z > H * .019:
            names.append((n(k), num(k), px, py - z * 2.05, z))
    for i, (k, p, r) in enumerate(tiny):                     # tiny names over the tiny worlds, every second one a little higher
        px, py, u = R.project(C, p, W, H)
        z = H * .0125
        T.put(im, T.text(n(k), z, (255, 255, 255), 560), px, py - z * (1.1 if i % 2 == 0 else 2.5))
    for a, b, x, y, z in names:
        for i in range(7):                                   # names never lie on each other: first a little smaller, then higher
            w = max(T.width(a, z, 560), T.width(b, z * .50, 540)) / 2
            x = min(max(x, w + H * .02), W - w - H * .02)
            if not any(abs(x - q[0]) < w + q[2] + H * .01 and abs(y - q[1]) < (z + q[3]) * .95 for q in done):
                break
            if i < 3 and z > H * .030:
                z *= .86
            elif y - z * 1.9 > H * .05:
                y -= z * 1.9
        done.append((x, y, w, z))
        T.put(im, T.text(a, z, (255, 255, 255), 560), x, y)
        if b:
            T.put(im, T.text(b, max(z * .50, H * .017), (246, 247, 250), 540), x, y + z * 1.2)
    return _save(im, path)


def number(c, k):
    """the one number of a world in this scene, as it stands on the screen"""
    if c["kind"] == "trip":
        return "0 km" if k == "sun" else D.far(k)
    if c["kind"] == "walk":
        return S.text(k, c["metric"])
    if c["kind"] == "light":
        m = A[k]["au"] * 1e6 / 299792.458 / 60
        return f"{int(m)} min {round(m % 1 * 60):02d} s" if m < 60 else f"{int(m // 60)} h {int(m % 60):02d} min"
    return D.big(A[k])


SAY = {"trip": "one flight past every world, the numbers are the true distance", "walk": "real sizes, and one more real number", "size": "true size comparison", "drop": "a ball falls 100 m with the real gravity", "spin": "every world turns at its real speed", "race": "a race at real orbit speed", "light": "a ray of sunlight and a clock", "sky": "the real size in our sky", "tower": "numbers become towers"}


BEST = ["rstarship", "saturn5", "rshuttle", "rfalcon9", "rfalconh", "rsls", "rn1", "rnewglenn", "rariane5", "rsoyuz2", "rv2", "relectron", "rlm5", "rproton", "renergia", "ratlas5", "rdelta4h", "rvulcan", "rh3", "rlvm3", "rpslv", "rnuri", "rtitan4", "rdelta2", "rsputnikr", "rredstone", "ratlasd", "rtitan2",
        "rjuno1", "rvanguard", "rnewshepard", "rfalcon1", "rblackarrow", "rariane4", "rvegac", "rh2a", "astronaut", "pyramid", "eiffel",
        "sgra", "m87", "ton618", "bhphoenix", "cygnus", "gaia3", "bgaia1", "bgw150914", "bgw190521", "bgw231123", "earth", "jupiter", "sun", "m31", "bhcena", "bhm104", "bhm81", "bhm82", "bh3c273", "bhcyga", "bhherca", "oj287", "holm15", "bhic1101", "bhm49", "bhn1277", "bhpon", "bhj1120", "bhn4889", "bhn1600", "bhsmss", "ba1689",
        "milkyway", "andromeda", "gm33", "glmc", "gsmc", "gm51", "gm101", "gm104", "gm81", "gm82", "gm64", "gcena", "ghoag", "gcartwheel", "ggm87", "gic1101", "gngc6872", "gngc1300", "gngc1365", "gm83", "gm63", "gm74", "gngc6946", "gngc4565", "gngc253", "gherca", "gleo1", "gugc2885", "gngc1275", "gm77", "gm106", "orion", "crab"]

D.FAME = set(BEST[:24]) | set(BEST[36:64]) | set(BEST[65:86]) | set("moon mars venus saturn neptune uranus mercury pluto titan europa io ganymede ceres proxima sirius vega rigel arcturus antares betelgeuse vycma woh stephenson iss hubble webb corbiter clander csputnik apophis bennu everest burj universe solar dna virus chicxulub".split())


def seo(P):
    """title, description with chapters, hashtags and tags. Only true words"""
    names = [n(k) for k in P["heroes"]]
    mm = lambda f: f"{int(f / S.FPS) // 60}:{int(f / S.FPS) % 60:02d}"                                         # noqa: E731
    title = P["title"]
    for add in (" | 3D Space Comparison", " | 3D Space", " in 3D"):
        if len(title + add) <= 82 and "3D" not in title:
            title += add
            break
    way = P["topic"].startswith("journey")
    c = P["chapters"][0]
    sc = S.make(c["kind"], c["keys"], "classic", "", random.Random(c["seed"]), c.get("metric"), c.get("leg"))
    seen = list(dict.fromkeys(sc.keys))
    fact = [f"- {a}: {b}" for a, b in sc.facts()] if c["kind"] == "show" else [f"- {a}: {b}" for _, a, b in sc.marks()] if hasattr(sc, "marks") else [f"- {n(k)}: {number(c, k)}" + {"trip": " from the Sun", "sky": " wide", "size": " wide" if A[k]["kind"] != "thing" else ""}.get(c["kind"], "") + f" ({A[k]['tag']})" for k in sc.keys]
    kinds = list(dict.fromkeys(c["kind"] for c in P["chapters"]))
    four = P["res"] == "4k"
    tags = ["space", "universe", "astronomy", "solar system", "planets"] + [x.lower() for x in names] + ["size comparison", "3d comparison", "space facts", "educational", "science", "learn space", "space for kids", "no talking"]
    tags += {"trip": ["distance from the sun", "how far are the planets", "space travel"], "walk": [WORD_M.get(c.get("metric"), "").lower(), "planets compared"], "sky": ["planets instead of the moon"], "light": ["speed of light"], "size": ["planet size comparison"]}.get(kinds[0], [])
    fam = P["topic"].split("|")[0]
    new = {"rocket": ["rocket", "rockets", "rocket size comparison", "biggest rocket", "spaceflight", "rocket launch", "nasa", "space exploration"], "craft": ["spacecraft", "spacecraft size comparison", "space station", "satellite", "spaceflight", "nasa", "space exploration"],
           "galaxy": ["galaxy", "galaxies", "galaxy size comparison", "biggest galaxy", "how big is the universe", "deep space"], "blackhole": ["black hole", "black hole size comparison", "biggest black hole", "supermassive black hole", "deep space"],
           "universe": ["universe size comparison", "planets", "stars", "star size comparison", "galaxies", "nebula", "black hole", "how big is the universe", "size of the universe"], "nebula": ["nebula", "nebula size comparison", "nebulae", "orion nebula", "star birth", "deep space", "stars"],
           "cluster": ["star cluster", "supercluster", "laniakea", "virgo supercluster", "galaxies", "how big is the universe"]}.get(fam)
    if new:                                                  # no planets in these videos: words that are true for them
        tags = ["space", "universe", "astronomy"] + new + [x.lower() for x in names] + ["size comparison", "3d comparison", WORD_M.get(c.get("metric"), "").lower(), "space facts", "educational", "science", "learn space", "space for kids", "no talking"]
        tags = [t for t in tags if t]
    if any(A[k]["kind"] == "hole" for k in seen):
        tags += ["black hole", "black holes"]
    if sum(A[k]["kind"] == "star" for k in seen) > 2:
        tags += ["stars", "star size comparison"]
    if four:
        tags += ["4k", "4k space"]
    t_ = P["title"]                                          # the main search words, true for this video
    thing = {"universe": "universe", "nebula": "nebula", "cluster": "galaxy cluster", "rocket": "rocket", "craft": "spacecraft", "galaxy": "galaxy", "blackhole": "black hole", "moons": "moon", "near": "asteroid", "ast": "asteroid", "comet": "comet"}.get(fam)
    if not thing:
        last = A[seen[-1]]["kind"]
        thing = next((b for a, b in (("Black Hole", "black hole"), ("Asteroid", "asteroid"), ("Comet", "comet"), ("Moon:", "moon"), ("Moons", "moon"), ("Star", "star")) if a in t_), "black hole" if last == "hole" and fam == "howbig" else "star" if last == "star" and fam == "howbig" else "planet")
    many = {"universe": "space objects", "nebula": "nebulae", "galaxy": "galaxies", "spacecraft": "spacecraft"}.get(thing, thing + "s")
    what_ = WORD_M.get(c.get("metric"), "")
    first = "universe size comparison" if way else {"trip": "distance from the sun", "light": "speed of light", "sky": "planets instead of the moon"}.get(c["kind"]) or \
        (f"{many} compared" if what_ else f"{thing} size comparison")
    wide = {"space", "universe", "astronomy", "science", "educational"}                                        # the main search words first, the wide ones last
    tags = [first] + [t for t in tags if t not in wide] + [t for t in tags if t in wide]
    T = []
    for t in dict.fromkeys(tags):
        if sum(len(x) + 3 for x in T) + len(t) < 470:
            T.append(t)
    if way:
        tags = ["universe size comparison", "size comparison", "from atom to universe", "scale of the universe", "3d comparison", "true size", "how big is the universe"] + tags
        T = []
        for t in dict.fromkeys(tags):
            if sum(len(x) + 3 for x in T) + len(t) < 470:
                T.append(t)
    hot = "".join(c for c in names[-1].title() if c.isalnum())
    hs = ["#space", "#universe", "#astronomy", {"universe": "#galaxy", "nebula": "#nebula", "cluster": "#galaxy", "rocket": "#rocket", "craft": "#spacecraft", "galaxy": "#galaxy", "blackhole": "#blackhole"}.get(fam, "#planets"), "#" + hot, "#science", "#education", "#3danimation"]
    d = [f"{P['title']}. Real things in 3D{' and 4K' if four else ''}, each with its name and one real number. No speaker, only calm space sound.", f"{first.capitalize()}: {len(seen)} real objects, from {the(seen[0])} to {the(seen[-1])}. The numbers come from real measurements, and the sources are at the end.", "", "WHAT YOU SEE"]
    leg = c["leg"]
    step = max(1, math.ceil(10.5 / leg))                     # YouTube wants 10 seconds or more between two times
    if c["kind"] == "show":
        d += [f"{mm(a * S.FPS)} {b}" for a, b in sc.scenes()]
    elif hasattr(sc, "marks"):
        last = 0
        d.append("0:00 Start")
        for a, b, _ in sc.marks():
            if a - last >= 10.5:
                d.append(f"{mm(a * S.FPS)} {b}")
                last = a
    elif c["kind"] in ("size", "walk"):                                # the true moments, 10 seconds or more apart
        what = WORD_M.get(c.get("metric")) or ("Height" if fam == "rocket" else "Size")
        d, last = d + [f"0:00 {P['title'].split(':')[0]}"], 0
        for a, k in zip(sc.t, sc.keys):
            if a - last >= 10.5 and sc.frames / S.FPS - a >= 10.5:
                d.append(f"{mm(a * S.FPS)} {n(k)} {what}: {number(c, k)}")
                last = a
    else:
        d += [f"{mm(i * leg * S.FPS)} {n(k)}" for i, k in enumerate(sc.keys) if i % step == 0 and (i + step <= len(sc.keys) or i == 0)]
    d += ["", "REAL FACTS"] + fact + ["", f"In this video: " + ", ".join(n(k) for k in seen) + ".", "",
          ("SIZES: width, or height for towers, rockets and the mountain. Small things are shown as models: real atoms and cells have no such colors.\n\n" if way else "") + ("THE SOUND: there is no sound in empty space. The calm space sound is original and was made for this video." if getattr(sc, "open", False) else "THE SOUNDS: there is no sound in empty space. The sound of each " + ("thing" if new else "world") + " is made for this video from its facts: large ones sound deep, small ones high. The calm music is original and was made for this video."), "",
          ("SIZES: the first scene shows the true sizes. In the other scenes small worlds are drawn larger, so you can see them all.\n\n" if c["kind"] == "show" else "SIZES: all sizes are true to each other.\n\n" if c["kind"] in ("size", "walk") and not way else "") + {"rocket": "HEIGHT: the whole rocket on the ground. The models are simple, their height and width are true. Payload is what the rocket can bring to a low orbit.\n\n", "craft": "The models are simple, their size is true.\n\n", "galaxy": "SIZES: the part with the visible stars. Galaxies without a photo are drawn by their type.\n\n", **dict.fromkeys(("universe", "nebula", "cluster"), "PICTURES: nebulae are real telescope photos, some show the bright main part. Galaxies without a photo, clusters and the universe are models. Black holes: the event horizon, the colors are an artist's idea.\n\n"), "blackhole": "SIZES: the event horizon for the measured mass, without spin. The colors of the glowing discs are an artist's idea.\n\n"}.get(fam, "") + "GOOD TO KNOW: \"~\" means that scientists still measure and the number can change." + (" The surfaces of planets around other stars are an artist's idea, nobody has seen them yet." if any(A[k].get("artist") for k in seen) else "") + (" The stars are shown in stronger colors than the eye would see." if sum(A[k]["kind"] == "star" for k in seen) > 1 else "") + (" In the light chapter the distances are made shorter; the clock is real." if "light" in kinds else "") + (" The race track is as long as the way from Earth to the Moon (384,400 km), every world moves with its real orbit speed." if "race" in kinds else "") + (" The ball falls 100 m without air." if "drop" in kinds else "") + (" Gravity and weight of the giant planets are for the top of their clouds." if kinds and ("drop" in kinds or any(c.get("metric") in ("g", "kg") for c in P["chapters"])) else ""), "",
          "SOURCES", "Facts: NASA Planetary Fact Sheet, NASA Exoplanet Archive, NASA JPL Small-Body Database, published star and black hole measurements." if not new else "Facts: Wikipedia articles of these objects (CC BY-SA 4.0), which name the makers and the published measurements.", "Planet maps: Solar System Scope (CC BY 4.0, colors adjusted), NASA, USGS.", *(["Photos (CC BY 4.0, cut out and moved) - " + "; ".join(CO.credits(seen)) + "."] if CO.credits(seen) else []), "", "Which one should come next? Write it in the comments.", "", " ".join(dict.fromkeys(hs))]
    size = lambda: len("\n".join(d))                                                                           # noqa: E731
    if size() > 4850:                                        # too long for YouTube: the sources at the end must stay, so the lists get shorter
        d = [x for x in d if not x.startswith("In this video: ")]
    while size() > 4850:
        f = [i for i, x in enumerate(d) if x in fact]
        if len(f) < 8:
            break
        d.pop(f[len(f) // 2 + (1 if size() % 2 else -1) * (size() % (len(f) // 2 - 1))])
    L = P["short"]["keys"][:-1] or P["short"]["keys"]         # the Short is named after something everybody knows
    known = L[0] if way else next((k for k in ("earth", "saturn5", "iss", "milkyway", "sun", "jupiter", "moon", "mars") if k in L), L[0])
    return dict(title=title[:100], description="\n".join(d)[:4900], tags=T, seed=P["seed"], topic=P["topic"], seconds=round(P["frames"] / S.FPS, 1), res=P["res"], thumbnail_text=P["big"],
                short_titles=[((f"Journey to the Center of {'the ' if P['short']['keys'][0] in ('sun', 'moon', 'earth') else ''}{n(P['short']['keys'][0])}" if c["kind"] == "deep" else P["title"].split(":")[0]) + " #shorts") if c["kind"] in ("show", "close", "deep", "stand") else (" to ".join(dict.fromkeys((n(known), n(P["short"]["keys"][-1])))) + {"trip": ": Real Distance", "walk": ": " + WORD_M.get(c.get("metric"), ""), "sky": " in Our Sky", "light": " at Light Speed"}.get(c["kind"], ": Real Size Comparison") + " #shorts")[:100]],
                short_description=(P["title"].split(":")[0] if hasattr(sc, "marks") else f"From {n(known)} to {n(P['short']['keys'][-1])}") + ", with real numbers. Planet maps: Solar System Scope (CC BY 4.0), NASA, USGS.\n\n#shorts #space " + hs[3] + " #universe #science")


if __name__ == "__main__":
    import csv
    import datetime
    L = order()
    with open(sys.argv[2], "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["Number", "Year", "Date", "Title", "Type", "Group", "Worlds"])
        d = datetime.date(2027, 1, 5)
        for i, v in enumerate(L[:2080]):                     # four videos a week, 10 years
            t = d + datetime.timedelta(days=(i // 4) * 7 + (0, 2, 4, 5)[i % 4])
            w.writerow([i + 1, i // 208 + 1, t.isoformat(), v["title"], v["fam"], "new idea" if i < DIFFERENT else "close to an earlier video", ", ".join(n(k) for k in v["keys"])])
    print(len(L), "ideas,", min(len(L), 2080), "in the plan,", DIFFERENT, "really different")
