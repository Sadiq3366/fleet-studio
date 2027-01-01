"""One idea per video, made from NASA tables (facts.json). A theme = worlds + ONE number. A theme only counts when enough worlds have that number measured,
and when it is really different: never more than 60 % the same worlds as another video with the same number."""
import collections
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
WORD = {"km": "Real Size", "g": "Real Gravity", "esc": "Escape Speed", "turn": "Real Spin", "year": "Length of a Year", "temp": "Temperature", "ly": "Distance From Earth", "au": "Distance From the Sun", "suns": "Real Size", "heat": "Temperature"}
ENDS = {"km": ("Smallest", "Largest"), "suns": ("Smallest", "Largest"), "temp": ("Coldest", "Hottest"), "heat": ("Coolest", "Hottest"), "year": ("Fastest", "Slowest"), "ly": ("Nearest", "Farthest")}
LOW = 9                                                      # fewer worlds do not fill a video


def load(path=None):
    O = json.load(open(path or os.path.join(HERE, "facts.json"), encoding="utf-8"))
    stars = {}
    for q in O:
        if q["group"] == "comet":                            # one person can find many comets: only the full name is clear, like 81P/Wild 2
            q["name"] = re.sub(r" \(.*", "", q["full"]).strip()
        if q.get("year_d"):
            q["year"] = q["year_d"] / 365.25
        elif q.get("year_y"):
            q["year"] = q["year_y"]
        if q["group"] == "exo" and q.get("host_suns") and q.get("host_t") and q.get("ly"):
            stars[q["host"]] = dict(name=q["host"], group="star", suns=q["host_suns"], heat=q["host_t"] - 273.15, ly=q["ly"], src=q["src"])
    return O + list(stars.values())


def themes(O):
    """-> (weight, key, title, metric, [names]); weight 1 = strong subject, 2 = good, 3 = for people who love details"""
    G, T = collections.defaultdict(list), []
    for q in O:
        G[q["group"]].append(q)

    def put(w, key, title, m, L):
        L = [q for q in L if q.get(m) is not None]
        if len(L) >= LOW or (len(L) >= 5 and key.startswith("sys")):
            T.append((w, key, title, m, [q["name"] for q in sorted(L, key=lambda q: q[m])][:60]))

    def cut(L, m, n=36):
        L = sorted([q for q in L if q.get(m) is not None], key=lambda q: q[m])
        return [L[i:i + n] for i in range(0, len(L) - n // 2, n)]

    for p in ("Jupiter", "Saturn", "Uranus", "Neptune"):
        for m in ("km", "g", "esc"):
            put(1, f"moons|{p}|{m}", f"The Moons of {p}: {WORD[m]}", m, [q for q in G["moon"] if q["parent"] == p])
    for m in ("km", "g", "esc"):
        put(1, f"moons|all|{m}", f"Every Measured Moon: {WORD[m]}", m, G["moon"])
    systems = collections.defaultdict(list)
    for q in G["exo"]:
        systems[q["host"]].append(q)
    few = []
    for h, L in systems.items():                             # a whole family of planets beside ours
        if len(L) >= 5:
            put(1, f"sys|{h}|km", f"The {len(L)} Worlds of {h} Beside Our Planets: Real Size", "km", L)
            put(2, f"sys|{h}|year", f"The {len(L)} Worlds of {h}: The Real Length of a Year", "year", L)
            put(2, f"sys|{h}|temp", f"The {len(L)} Worlds of {h}: The Real Temperature", "temp", L)
        elif len(L) >= 3 and L[0].get("ly"):
            few.append((L[0]["ly"], h, L))
    few.sort(key=lambda q: (q[0], q[1]))
    for i in range(0, len(few) - 2, 4):                      # four small families at about the same distance
        q = few[i:i + 4]
        put(2, "sys|" + "+".join(x[1] for x in q) + "|km", f"{len(q)} Planet Families {q[0][0]:,.0f} to {q[-1][0]:,.0f} Light-Years Away: Real Size", "km", [p for x in q for p in x[2]])
    for m in ("km", "turn", "year", "moid"):
        WORD.setdefault("moid", "Closest Way to Earth's Orbit")
        for i, L in enumerate(cut(G["near"], m, 36)):
            put(1, f"near|{m}|{i}", f"Asteroids Near Earth, Part {i + 1}: {WORD[m]}", m, L)
    for m in ("km", "turn", "year"):
        for i, L in enumerate(cut(G["asteroid"], m, 45)):
            put(2, f"ast|{m}|{i}", f"Giants of the Asteroid Belt, Part {i + 1}: {WORD[m]}", m, L)
    for m, t in (("km", "Real Size of Their Cores"), ("year", "Time for One Trip Around the Sun"), ("ad", "Farthest Distance From the Sun"), ("turn", "Real Spin")):
        for i, L in enumerate(cut(G["comet"], m, 36)):
            put(1 if i == 0 else 2, f"comet|{m}|{i}", f"Comets, Part {i + 1}: {t}", m, L)
    for g, name in (("exo", "Planets of Other Stars"), ("star", "Stars")):
        for m in (("km", "temp", "year", "ly") if g == "exo" else ("suns", "heat", "ly")):
            parts = cut(G[g], m, 40)
            for i, L in enumerate(parts):                    # the two ends of a list are the records: nearest, hottest, fastest
                end = ENDS[m][0 if i == 0 else 1]
                put(1 if i in (0, len(parts) - 1) else 3, f"{g}|{m}|{i}", f"The {end} {'Planets With a Measured Size' if g == 'exo' else 'Stars With Measured Planets'}: {WORD[m]}" if i in (0, len(parts) - 1) else f"{name}: {WORD[m]}, Part {i + 1} of {len(parts)}", m, L)
    for y in range(1999, 2027):
        L = [q for q in G["exo"] if q["found"] == y]
        for m in ("km", "temp"):
            put(2, f"found|{y}|{m}", f"New Worlds Found in {y}: {WORD[m]}", m, sorted(L, key=lambda q: q.get("ly", 1e9))[:40])
    return T


def different(T, lim=.6):
    keep, by = [], collections.defaultdict(list)
    for t in sorted(T, key=lambda t: t[0]):
        s = set(t[4])
        if all(len(s & k) / len(s | k) <= lim for k in by[t[3]]):
            by[t[3]].append(s)
            keep.append(t)
    return keep


if __name__ == "__main__":
    O = load()
    T = themes(O)
    K = different([t for t in T if t[0] < 3])                # weight 3 = filler, not in the plan
    print(len(O), "objects;", len(T), "themes;", len(K), "really different", sorted(collections.Counter(t[0] for t in K).items()))
    print(collections.Counter((t[0], t[1].split("|")[0]) for t in K))
    for t in K[::14]:
        print(t[0], t[2], len(t[4]))
