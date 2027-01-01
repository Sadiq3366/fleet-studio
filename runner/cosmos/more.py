"""Thousands of real worlds from the NASA tables (facts.json) as objects of the engine, and the ideas made with them (themes.py).
Their sizes and numbers are measured. Nobody has seen the surface of most of them: it is drawn to fit their size and temperature, and the description says so."""
import random
import re

from cosmos import data as D
from cosmos import themes as TE
from cosmos import things as TH

KEY, FACTS = {}, TE.load()
# already there, with a better model or a photo map. Group by group: there are asteroids called Io and Europa too
SAME = {("moon", D.A[k]["name"]): k for k, q in D.A.items() if q["kind"] in ("moonlet", "air", "rock") and k not in D.PLANETS}
SAME.update({(g, D.A[k]["name"]): k for k in TH.ROCK + ["ceres", "vesta"] for g in ("asteroid", "near")})
SAME["comet", "67P/Churyumov-Gerasimenko"] = "comet67p"
OTHER = {q["name"] for q in D.A.values() if q["kind"] in ("moonlet", "air", "rock", "star", "earth")}


def _exo(q, r):
    """what a planet of this size and heat can look like"""
    e, t = q["km"] / 12742, q.get("temp", 200)
    j = lambda a: a * r.uniform(.88, 1.12)                                                         # noqa: E731
    if e < 1.7:
        tex, c = ("venus_ground", (1.3, .72, .46)) if t > 900 else (r.choice(("mercury", "venus_ground", "callisto", "io")), (1.0, .84, .70)) if t > 100 else (r.choice(("mars", "ganymede", "titan")), (.92, .90, .96))
    elif e < 4.2:
        tex, c = r.choice(("neptune", "uranus", "venus")), (1.15, .88, .72) if t > 700 else (.95, 1.0, 1.0) if t > 200 else (.80, 1.0, 1.15)
    else:
        tex, c = r.choice(("jupiter", "saturn")), (1.25, .72, .52) if t > 1400 else (1.05, .88, .76) if t > 700 else (.86, .96, 1.08)
    return dict(tex=tex, color=tuple(j(x) for x in c), artist=True)


def _stone(key, q, r):
    k = q["km"]
    s = r.choice((7, 7, 2)) if k > 150 else r.choice((2, 6, 2)) if k > 5 else r.choice((2, 5, 6, 3)) if q["group"] != "comet" else r.choice((3, 2, 6))
    a = min(.62, max(.20, (q.get("albedo") or r.uniform(.05, .22)) * 1.7 + .12))                          # bright stones stay brighter than dark ones
    w = r.random() ** 1.5                                    # from grey to warm brown
    c = (a * (1 + .16 * w), a * (1 - .10 * w), a * (1 - .36 * w))
    D.add(key, re.sub(r" \(.*", "", q.get("full", q["name"])).strip() if q["name"] in OTHER else q["name"], "thing", "Comet" if q["group"] == "comet" else "Asteroid" if q["group"] != "moon" else q["parent"] + "'s moon", k, "", make=None, shapes=(TH.shape(s, c, r.uniform(0, 30)),), about=q["group"] != "moon", tall=False, see=1.0, wide=1.05, top=None, turns=.5)


def _all():
    for q in FACTS:
        r, name = random.Random(q["name"]), q["name"]
        if (q["group"], name) in SAME:
            KEY[q["group"], name] = SAME[q["group"], name]
            continue
        key = "x" + q["group"][0] + re.sub(r"[^a-z0-9]+", "", name.lower())
        if key in D.A:
            continue
        KEY[q["group"], name] = key
        if q["group"] == "exo":
            D.add(key, name, "exo", "Planet of another star", q["km"], about=True, **_exo(q, r))
        elif q["group"] == "star":
            D.add(key, name, "star", "Star with planets", q["suns"] * D.SUN, "star", temp=q["heat"] + 273.15, suns=q["suns"], about=True)
        elif q["group"] == "moon" and q["km"] > 420:          # round moons of Uranus: photographed only from one side
            D.add(key, name, "moonlet", q["parent"] + "'s moon", q["km"], r.choice(("charon", "dione", "rhea")), artist=True)
        else:
            _stone(key, q, r)
        D.A[key].update(more=True, ly=q.get("ly"), g=q.get("g"), esc=q.get("esc"))
        if q.get("moid"):
            D.A[key]["moid"] = q["moid"] * 149.5979
        if q.get("turn"):
            D.A[key]["day"] = q["turn"]
        if q.get("year"):
            D.A[key]["year"] = q["year"] * 365.25
        if q["group"] == "exo" and q.get("temp") is not None:
            D.A[key]["t"] = q["temp"]
    for q in FACTS:                                          # numbers that were missing for worlds that were there before
        k = KEY.get((q["group"], q["name"]))
        if k:
            for a, b in (("day", q.get("turn")), ("g", q.get("g")), ("esc", q.get("esc")), ("year", q.get("year") and q["year"] * 365.25), ("moid", q.get("moid") and q["moid"] * 149.5979)):
                if b and not D.A[k].get(a):
                    D.A[k][a] = b
        if k and q.get("ly") and not D.A[k].get("ly"):
            D.A[k]["ly"] = q["ly"]


_all()
BY = {}
for _q in FACTS:
    BY.setdefault(_q["name"], []).append(_q)
OURS = ["earth", "neptune", "jupiter", "sun"]
METRIC = {"g": "g", "esc": "esc", "turn": "day", "year": "year", "temp": "heat", "ly": "ly", "moid": "moid", "heat": "temp"}


def metric(key):
    return next((METRIC[p] for p in key.split("|")[1:] if p in METRIC), None)


GROUP = {"sys": ("exo",), "exo": ("exo",), "found": ("exo",), "star": ("star",), "near": ("near",), "ast": ("asteroid",), "comet": ("comet",), "moons": ("moon",)}
MARK = {"near": ["astronaut", "pyramid", "eiffel", "burj", "everest"], "comet": ["burj", "everest", "chicxulub"], "ast": ["everest", "moon"], "moons": ["everest", "moon"], "found": ["earth", "neptune", "jupiter"], "exo": ["earth", "jupiter"], "star": ["earth", "jupiter", "sun"]}


def ideas():
    """-> (weight, family, key, title, worlds in order of size, heroes)"""
    out = []
    for w, key, title, m, names in TE.themes(FACTS):
        fam = key.split("|")[0]
        if m == "ad":
            continue
        L = [KEY[g, x] for x in names for g in GROUP[fam] if (g, x) in KEY]
        L = [k for k in dict.fromkeys(L) if k in D.A]
        real = sorted(L, key=lambda k: -D.A[k]["km"])
        if fam == "sys":
            L += OURS + [KEY["star", h] for h in key.split("|")[1].split("+") if ("star", h) in KEY]
        else:
            L += MARK[fam]
        v = metric(key)
        L = [k for k in L if not v or D.value(k, v) is not None or (v == "day" and D.A[k].get("day"))]
        L = sorted(dict.fromkeys(L), key=lambda k: D.A[k]["km"])
        if len(L) < 9:
            continue
        h = {"sys": ["neptune", "earth"] + real[:3], "near": real[:2] + ["eiffel", "burj"], "comet": real[:2] + ["everest"], "ast": real[:3] + ["moon"], "moons": real[:4]}.get(fam, real[:3] + MARK.get(fam, ["earth"])[:1])
        out.append((w, fam, key, title, L, h))
    return out
