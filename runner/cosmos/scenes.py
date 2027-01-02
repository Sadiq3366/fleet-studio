"""The kinds of scenes. Every scene knows for every picture: what stands where (true sizes, true speeds), the camera, the words, and
the moments that make a sound. Only the numbers in data.py decide what happens."""
import math

import numpy as np

from cosmos import data as D
from cosmos import ray as R
from cosmos import things as TH

FPS = 30
LOOKS = {                                                    # one look per video: light, floor, colour of the words and lines
    "classic": dict(floorcol=(.05, .053, .062), mirror=.30, accent=(255, 214, 90), glow=(0, 0, 0), sun=(1, .97, .92)),
    "deepblue": dict(floorcol=(.018, .035, .085), mirror=.36, accent=(110, 200, 255), glow=(.004, .012, .035), sun=(.95, .98, 1.0)),
    "nebula": dict(floorcol=(.055, .02, .075), mirror=.36, accent=(255, 140, 235), glow=(.03, .006, .035), sun=(1, .94, .97)),
    "ember": dict(floorcol=(.075, .032, .018), mirror=.32, accent=(255, 170, 80), glow=(.035, .010, .003), sun=(1, .93, .82)),
    "aurora": dict(floorcol=(.012, .055, .05), mirror=.36, accent=(120, 255, 190), glow=(.003, .028, .020), sun=(.96, 1, .97)),
    "silver": dict(floorcol=(.10, .105, .115), mirror=.24, accent=(255, 255, 255), glow=(.012, .013, .016), sun=(1, 1, 1)),
    "blackglass": dict(floorcol=(.006, .006, .008), mirror=.52, accent=(255, 200, 60), glow=(0, 0, 0), sun=(1, .97, .92)),
    "crimson": dict(floorcol=(.07, .012, .02), mirror=.38, accent=(255, 110, 110), glow=(.032, .003, .007), sun=(1, .95, .92)),
}


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * x * (x * (x * 6 - 15) + 10)


def heat(t):
    """colour of a star with this temperature"""
    x = t / 100
    r = 1.0 if x <= 66 else 1.293 * (x - 60) ** -.1332
    g = .39 * math.log(x) - .632 if x <= 66 else 1.13 * (x - 60) ** -.0755
    b = 1.0 if x >= 66 else 0.0 if x <= 19 else .543 * math.log(x - 10) - 1.196
    return tuple(max(.02, min(1, c)) ** 2.2 for c in (r, g, b))


def body(key, pos, r, spin=0.0, tilt=None, alpha=1.0, lean=0.0, rot=None):
    """one world as a ball for the ray tracer"""
    q = D.A[key]
    if q.get("light"):
        from cosmos import cosmic
        return cosmic.body(key, pos, r, spin)
    if q["kind"] == "thing":
        return TH.place(key, pos, r, spin, spin * .1)
    k, t = q["kind"], q.get("tilt", 0) if tilt is None else tilt
    if isinstance(t, tuple):                                 # a black hole in open space: its disc is never seen exactly from the side
        return R.ball(pos, r, None, R.HOLE, R.turn(t[0], 0, t[1]), q.get("disc", (1, .62, .28)), 1.9)
    t = 180 - t if t > 90 else t                             # over 90 degrees means "turns backwards": the minus sign of its day says that already
    rot = R.turn(t, spin, lean) if rot is None else rot
    if k == "star":
        h = heat(q["temp"])
        c = (1.0, .66, .42) if key == "sun" else tuple(1.1 * (x / max(h)) ** (2.7 if q["temp"] < 5200 else 2.1) for x in h)     # stronger colour than the eye sees, same order: red = cool, blue = hot
        a = (1, .36, .07) if key == "sun" else c
        return R.ball(pos, r, q["tex"], R.STAR, rot, c, 1.9 if key == "sun" else 1.7, a, 1.0, alpha=alpha)
    if k == "hole":
        return R.ball(pos, r / 1.0, None, R.HOLE, R.turn(0, 0, -11 + lean + q.get("lean", 0)), q.get("disc", (1, .62, .28)), 1.9)
    o = dict(color=q.get("color", (1, 1, 1)), alpha=alpha)
    if key == "earth":
        o.update(air=(.25, .5, 1), air_power=.42, bump=.25)
    elif k in ("air", "exo"):
        o.update(air={"venus": (1, .85, .5), "mars": (1, .6, .4), "titan": (1, .65, .25)}.get(key, (.6, .75, 1)), air_power=.14, bump=.9 if key == "mars" else 0)
    elif k in ("gas", "ice"):
        o.update(air=(.9, .8, .7) if k == "gas" else (.4, .7, 1), air_power=.07)
    else:
        o.update(bump=1.3)
    if key == "uranus":
        o["color"] = (.66, .72, .74)
    if key in ("jupiter", "saturn", "venus"):
        o["color"] = (.80, .78, .75)                         # bright clouds: keep their pattern visible
    if key in ("enceladus", "tethys", "dione", "mimas", "rhea"):
        o["color"] = (.52, .54, .57) if key == "enceladus" else (.72, .72, .72)       # bright ice: its cracks must stay visible
    if key == "mars":
        o["color"] = (.88, 1.02, 1.05)
    if key == "saturn":
        o.update(ring=(1.24, 2.27))
    if key == "uranus":
        o.update(ring=(1.64, 2.01, 1))
    return R.ball(pos, r, q["tex"], R.PLANET, rot, **o)


def see(key):
    """how much room a thing needs in the picture, in its own half sizes"""
    return 3.0 if D.A[key]["kind"] == "hole" else D.A[key].get("see", 1.0)


def reach(key):
    """how wide a world is, with its ring, in its own radii"""
    if D.A[key]["kind"] == "thing":
        return D.A[key]["wide"]
    return {"saturn": 2.1}.get(key, 7.9 if D.A[key]["kind"] == "hole" else 1.0)


def place(key):
    """in open space: (half height of the view in radii of the thing, how far right of the middle it stands in those units)"""
    q = D.A[key]
    if q["kind"] == "hole":
        return 2.05, 1.55
    if q.get("light"):
        return .70 * see(key), 1.95
    return (.72, 1.55) if key == "saturn" else (.55, 2.30)


def room(key, before, ratio):
    """how far the thing before it must stand away (in units of the view), so that the name of this one never lies on it"""
    z, o = place(key)
    q = 1 / z
    size = min(.44, .40 * q * see(key) + .02)
    b, n = q * 1.02, len(D.A[key]["name"])
    half = .335 * size * max(n, 11)
    left = max(o - max(1.80 * b, .62 * b + .577 * size * n), -5.12 + half) - half
    return min(o + 4.45, o - left + .12 + q * math.sqrt(max(0.0, ratio ** 2 - .30 ** 2)) * (.8 if D.A[before].get("light") else 1.0))        # but a part of it stays in the picture, to compare


def beyond(rho, edge=5.75, far=9.35):
    """how far right the middle of a ball of this size must stand, so that nothing of it is in the picture yet (seen in perspective)"""
    e, a, b = math.atan(edge / far), 0.0, 60 * (1 + rho)
    for _ in range(50):
        m = (a + b) / 2
        w = math.hypot(m, far)
        if rho >= w or math.atan(m / far) - math.asin(rho / w) < e:
            a = m
        else:
            b = m
    return b


def times(x):
    """a factor in simple words"""
    return f"{x / 1e9:,.1f} billion".replace(".0 ", " ") if x >= 1e9 else f"{x / 1e6:,.0f} million" if x >= 2e6 else f"{x:,.0f}" if x >= 9.5 else f"{x:.1f}".replace(".0", "")


def lesson(kind, keys, m=None):
    """the ONE sentence of a chapter. Every number is worked out from data.py"""
    q, name = D.A, lambda k, first=False: ("The " if first else "the ") * (k in ("moon", "sun")) + D.A[k]["name"]                # noqa: E731
    about = lambda *k: "about " if any(q[x].get("about") for x in k) else ""                                  # noqa: E731
    if kind == "size":
        a = max(keys, key=lambda k: q[k]["km"])
        b = "sun" if q[a]["kind"] in ("star", "hole") and a != "sun" else "earth" if a != "earth" else max([k for k in keys if k != a], key=lambda k: q[k]["km"])
        if q[a]["km"] < q[b]["km"]:
            return f"{name(b, True)} is {about(a, b)}{times(q[b]['km'] / q[a]['km'])} times as wide as {name(a)}"
        return f"{name(a, True)} is {about(a, b)}{times(q[a]['km'] / q[b]['km'])} times as wide as {name(b)}"
    if kind == "drop":
        a, b = max(keys, key=lambda k: q[k]["g"]), min(keys, key=lambda k: q[k]["g"])
        return f"{name(a, True)} pulls {times(q[a]['g'] / q[b]['g'])} times as hard as {name(b)}"
    if kind == "spin":
        a = min(keys, key=lambda k: abs(q[k]["day"]))
        d = abs(q[a]["day"])
        return f"{name(a, True)} turns once in only {d:.0f} hours" if d < 48 else f"{name(a, True)} needs {d / 24:.0f} days for one turn"
    if kind == "race":
        if all(q[k].get("au") for k in keys):
            return "Closer to the Sun means faster"
        a = max(keys, key=lambda k: q[k]["v"])
        return f"{name(a, True)} flies {q[a]['v']:.0f} km every second"
    if kind == "light":
        k = "earth" if "earth" in keys else max(keys, key=lambda k: q[k]["au"])
        s = q[k]["au"] * 1e6 / 299792.458 / 60
        return "The sunlight you see is 8 minutes old" if k == "earth" else f"Sunlight needs {s:.0f} minutes to reach {name(k)}" if s < 100 else f"Sunlight needs {s / 60:.1f} hours to reach {name(k)}"
    if kind != "tower":
        return ""
    v = {k: D.value(k, m) for k in keys}
    a, b = max(keys, key=v.get), min(keys, key=v.get)
    A, B, x, y = name(a, True), name(b, True), v[a], v[b]
    if m in ("g", "mass") and y > 0:
        c = "earth" if "earth" in keys and a != "earth" else b
        return f"{A} pulls {times(x / v[c])} times as hard as {name(c)}" if m == "g" else f"{A} is {times(x / v[c])} times as heavy as {name(c)}"
    return {"kg": f"On {name(b)} you would feel like {y:.0f} kg" if y >= 1 else f"On {name(b)} you would feel almost no weight", "esc": f"To leave {name(a)} you need {x:.0f} km every second" if x >= 2 else f"{A} is easy to leave", "moons": f"{A} has {x:.0f} moons" + (", Earth has one" if "earth" in keys and a != "earth" else ""),
            "rho": f"{B} is lighter than the same amount of water" if y < 1 else f"{A} is {x:.1f} times as dense as water", "au": f"{A} is {times(x / max(y, 1e-9))} times as far from the Sun as {name(b)}",
            "year": f"One year on {name(a)} is {x:.0f} years on Earth" if x >= 2 else f"One year on {name(b)} is only {y * 365.25:.0f} days", "jump": f"On {name(a)} you could jump {x:.0f} m high" if x >= 2 else f"On {name(a)} you could jump {x:.1f} m high",
            "heat": "Venus is hot enough to melt lead" if a == "venus" else f"{B} is {abs(y):.0f}°C below zero" if y < 0 else f"{A} is {x:.0f}°C hot", "temp": "Blue stars are hot, red stars are cooler",
            "holes": f"{A} is as heavy as {times(x)} Suns"}.get(m, "")


class Scene:
    """frames, frame(f) -> picture for ray.picture, labels(f) -> words in the world, hud(f) -> fixed words, events -> sounds"""
    learn = ""                                               # the one sentence at the end
    tall = False                                             # True = upright picture for a Short

    def __init__(self, keys, look, title, seconds):
        self.keys, self.look, self.title, self.frames, self.events = list(keys), look if isinstance(look, dict) else LOOKS[look], title, int(round(seconds * FPS)), []

    def env(self, f, **k):
        L = self.look
        return dict(dict(floorcol=L["floorcol"], mirror=L["mirror"], glow=L["glow"], suncol=L["sun"], time=f / FPS, turn=.7 + f / FPS * .004), **k)

    def say(self, f, k, *a):
        self.events.append((f / FPS, k) + a)

    def dark(self, f):
        return 1.0                                           # below 1 = a soft change to another place

    def labels(self, f):
        return []

    def hud(self, f):
        return []

    late = True                                              # the names come after the question


def tip(key):
    """height of a thing over the floor, with a little air"""
    TH.model(key)
    return D.A[key]["tip"] + 1.08


def compare(k):
    """how many Earths, Suns or Milky Ways side by side: the number a viewer remembers"""
    q = D.A[k]
    a = "milkyway" if q.get("sort") in ("galaxy", "web") else None if q["kind"] == "thing" else "sun" if q["km"] > 1.3 * D.A["sun"]["km"] else "earth"
    if not a or a == k or D.A[k].get("more") and q["kind"] == "thing" and not q.get("sort"):
        return ""
    x = q["km"] / D.A[a]["km"]
    w = D.A[a]["name"]
    if x < .95:
        return f"{100 * x:.0f}% of the {w}" if a == "milkyway" else f"{100 * x:.0f}% of Earth's width" if x >= .1 else ""
    if x >= 1000:
        x = round(x, 2 - int(math.floor(math.log10(x))))     # three digits are enough
    return f"{times(x)} × {w}" if x > 1.05 else ""


GROUP = (("The small worlds", ("moonlet", "dwarf", "rock")), ("The planets", ("air", "earth", "gas", "ice")), ("The stars", ("star",)), ("The black holes", ("hole",)))


LYKM = 9.4607e12


def tint(k):
    """the colour of the light around a thing"""
    q = D.A[k]
    if q["kind"] == "star":
        h = heat(q["temp"])
        return (1.0, .52, .16) if k == "sun" else tuple((x / max(h)) ** 1.9 for x in h)
    if q["kind"] == "hole":
        return tuple(c * .8 for c in q.get("disc", (1, .55, .2)))
    return {"nebula": (.75, .30, .55), "cluster": (.35, .50, 1.0), "galaxy": (.40, .42, 1.0), "web": (.45, .28, .95)}.get(q.get("sort"), (.22, .40, .95))


class Size(Scene):
    """the line-up: many things side by side on one black mirror stage, true sizes. Scenes of one video: a look at everything, then one after the other
    from small to large with the smaller ones still beside it, and a wide shot of the whole row after every group"""
    late = False
    most = 200.0                                             # a larger step is empty space: nothing of it could be seen, so the way is made shorter
    narrow = False
    WIDE = 9.4                                               # so many half sizes fit into the picture

    def warp(self, f):
        """the first seconds show the strongest moments of this video, one after the other, then it begins"""
        t = f / FPS
        if t >= self.H:
            return f
        for a, b, src, sp in self.hook:
            if a <= t < b:
                return (src + (t - a) * sp) * FPS
        return self.hook[-1][2] * FPS

    def previews(self, keys, real):
        """-> (from, to, moment in the video, speed)"""
        n, at = len(keys), lambda *w: next((keys.index(k) for k in w if k in keys and keys.index(k) > 1), None)           # noqa: E731
        sort = lambda s: [i for i, k in enumerate(keys) if D.A[k].get("sort") == s and i > 1]                   # noqa: E731
        want = [at("saturn", "jupiter", "neptune"), at("sun", "sirius"), at("betelgeuse", "stephenson", "uyscuti"), next((i for i in range(n - 1, 1, -1) if D.A[keys[i]]["kind"] == "hole"), None),
                at("helix", "orionneb", "pillars", "crabneb"), at("gm51", "milkyway", "andromeda", "gm101") or (sort("galaxy") or [None])[-1], n - 1]
        L = sorted({i for i in want if i is not None})
        for i in (round(n * .35), round(n * .6), round(n * .8), round(n * .5)):
            if len(L) < 5 and i > 1 and i not in L:
                L = sorted(L + [i])
        return L

    def __init__(self, keys, look, title, rng, hold=1.5, go=2.7, metric=None):
        self.metric = metric                                 # None = the size itself; else another true number under the names. The sizes stay true
        if metric:
            keys = [k for k in keys if val(k, metric) is not None]
        keys = self.keys_ = sorted(keys, key=lambda k: D.A[k]["km"])
        self.go, self.hold, n = go, hold, len(keys)
        real = [D.A[k]["km"] / 2 for k in keys]
        self.r, self.gone = [real[0]], [3e-4] * n
        for i in range(1, n):
            q = real[i] / real[i - 1]
            self.r.append(self.r[-1] * min(q, self.most))
            if q > self.most:                                # the small one is out of sight before the step ends
                self.gone[:i] = [.006] * i
        self.x, w = [0.0], [reach(k) for k in keys]
        for i in range(1, n):
            a, b = self.r[i - 1] * w[i - 1], self.r[i] * w[i]
            self.x.append(self.x[-1] + a + b + .14 * a + .16 * b)
        self.cut, self.first, self.home = None, None, None
        self.open = not any(D.A[k]["kind"] == "thing" and (D.A[k].get("make") or D.A[k].get("tall")) and k != "solar" for k in keys)      # towers and rockets stand on a floor, worlds float in open space
        if self.open:                                        # one thing after the other: while we look at one, the next is not in the picture yet, and empty space is between them
            self.x = [0.0]
            for i in range(1, n):
                z, o = place(keys[i - 1])
                L, b = self.r[i - 1] * z, self.r[i] * (min(w[i], 6.7))
                wide = room(keys[i], keys[i - 1], self.r[i - 1] / self.r[i]) * self.r[i] * place(keys[i])[0] if "hole" not in (D.A[keys[i]]["kind"], D.A[keys[i - 1]]["kind"]) else 0
                if self.narrow:
                    self.x.append(self.x[-1] + max(beyond(b / L, 2.45, 9.6) * L, 1.15 * (self.r[i - 1] * w[i - 1] + b)))      # black holes need this room: closer together they would bend each other out of shape
                    continue
                self.x.append(self.x[-1] + max(wide, (beyond(b * 1.07 / L) - o) * L, 1.3 * (self.r[i - 1] * w[i - 1] + self.r[i] * w[i])))
        self.H, self.hook = 0.0, []
        # the way of the camera: (time, place, half size of the view, number of the thing we look at)
        P, t = [], 0.0
        if n > 6 and self.open:                              # first seconds: the best moments of the whole video
            show = self.previews(keys, real)
            hd = 1.10 if n > 14 else .95
            self.H = hd * len(show) + .7
            t = self.H
        elif n > 6:                                          # first seconds: the end of the row, where the giant waits, then a long fall back to the smallest one
            b = self.r[n - 1] * see(keys[n - 1])
            x = self.x[n - 1] - .95 * b
            far = lambda i: math.log(self.r[n - 1] / self.r[i])                                                 # noqa: E731
            can = [i for i in range(n - 3) if 2.2 < far(i) < 10.5]
            self.first = next((keys.index(k) for k in ("sun", "earth", "astronaut", "sgra", "milkyway", "moon") if k in keys and keys.index(k) in can), can[0] if can else None)
            if self.first is None:
                P += [(0.0, x - .25 * b, b * .62, n - 1), (2.8, x, b * .74, n - 1)]
                t = 6.4
            else:                                            # a strong start: a thing everybody knows, then the picture opens until the giant of this video stands there; a soft dark moment, and the row begins
                j = self.first
                c, d = self.r[j] * see(keys[j]), 2.4 + .32 * far(j)
                P += [(0.0, self.x[j] - .30 * c, c * .74, j), (1.5, self.x[j] - .24 * c, c * .80, j), (1.5 + d, x, b * .86, n - 1), (4.0 + d, x + .05 * b, b * .76, n - 1)]
                self.cut = 4.0 + d
                t = self.cut + 1e-3
        self.t = []
        cut = self.groups = {} if self.open else self.breaks(keys)
        self.wide, self.dive = [], []
        fame = getattr(D, "FAME", ())                        # famous things stay longer, unknown ones pass quicker; the length of the whole video stays the same
        pace = [1.0 if n <= 12 else (1.12 if self.open else 1.35) if k in fame else .88 if self.open else .80 for k in keys]
        pace = [p * n / sum(pace) for p in pace]
        home = next((keys.index(k) for k in ("earth", "astronaut", "sun", "milkyway", "sgra") if k in keys), None)
        big = [i for i in cut if home is not None and 2.5 < math.log(self.r[i] / self.r[home]) < 10.5 and min(self.gone[:home + 1]) < .001] if n > 22 and metric != "day" else []
        big = min(big, key=lambda i: abs(i - .66 * n)) if big else None
        for i in range(n):
            hold, go = self.hold * pace[i], self.go * pace[min(i + 1, n - 1)]
            if self.open:                                    # look at it for a while, then a soft flight to the next one; only a flight to something much larger takes longer
                s = hold + go
                go = min(.55 * s, 2.1 + .22 * math.log(max(1.0, self.r[min(i + 1, n - 1)] / self.r[i])))
                hold = s - go
            L = self.r[i] * see(keys[i])
            b = self.x[i] - .42 * L                          # a little to the side: the smaller ones stay in the picture
            self.t.append(t)
            if self.open:
                z, o = place(keys[i])
                L = self.r[i] * z
                P += [(t, self.x[i] - o * L, L * 1.02, i), (t + hold, self.x[i] - (o - .05) * L, L, i)]      # the camera rests, the thing turns
            else:
                P += [(t, b, L * .90, i), (t + hold, b + .10 * L, L * .82, i)]  # close, and always a little in motion
            t += hold
            if i in cut:                                     # a wide shot of this group
                a = cut[i]
                c = self.group(a, i, .86)
                P += [(t + 3.0, c[0], c[1], i + .01), (t + 7.6, c[0] + .15 * c[1], c[1] * .96, i + .01)]
                self.wide.append((t + .6, t + 7.6 + .55 * go))
                t += 7.6
                if i == big:                                 # once in the second half: from the giants straight back to the thing everybody knows, and out again
                    d, H = 2.2 + .30 * math.log(self.r[i] / self.r[home]), self.r[home] * see(keys[home])
                    P += [(t + d, self.x[home] - .05 * H, H * 1.25, i + .01), (t + d + 2.4, self.x[home], H * 1.12, i + .01), (t + 2 * d + 2.4, c[0], c[1], i + .01)]
                    self.dive = [t + d, t + 2 * d + 2.4]
                    t += 2 * d + 2.4
            t += go
        t -= go
        e = self.group(max(0, n - 7), n - 1, 1.0)
        P += [(t + 3.0, e[0], e[1], n - 1), (t + 4.8, e[0] - .1 * e[1], e[1] * 1.03, n - 1)]
        t += 4.8
        j = next((keys.index(k) for k in (("sgra",) if D.A[keys[-1]]["kind"] == "hole" else ()) + ("earth", "astronaut", "sun", "milkyway", "sgra") if k in keys[:-4]), None)
        if n > (8 if self.open else 6) and j is not None and self.r[n - 1] > 25 * self.r[j] and min(self.gone) < .001 and metric != "day":       # the end: not the empty place beside the largest one, but the whole long way back home
            a = b = j                                        # home is never alone: its neighbours stand beside it
            while b < n - 5 and b < j + 3 and self.r[b + 1] < 14 * self.r[j]:
                b += 1
            while a > 0 and b - a < 4 and self.r[a - 1] * 9 > self.r[j]:
                a -= 1
            e = self.group(a, b, 1.28 if D.A[keys[b]]["kind"] == "hole" else 1.0)
            if self.open:                                    # home fills the picture again, like the first time
                z, o = place(keys[j])
                e, self.home = (self.x[j] - o * self.r[j] * z, self.r[j] * z), (j, t + 4.4)
            P += [(t + 5.2, e[0] - .05 * e[1], e[1] * 1.06, n - 1), (t + 8.4, e[0], e[1], n - 1)]
            t += 8.4
        self.P = P
        super().__init__(keys, look, title, t)
        if self.H:                                           # every preview: the moment when the next, larger thing comes into the picture
            for j, i in enumerate(show):
                a = hd * j
                last = j == len(show) - 1
                sp = 1.55
                self.hook.append((a, a + hd + (.7 if last else 0), max(self.H, self.t[i] - ((.95 if not last else .8) if not self.open else .42) * sp), sp if not last else 1.0))
                self.say(a * FPS, "hit", j, len(show))
            self.say(self.H * FPS, "begin")
        self.haze = rng.randrange(1000)
        self.side = rng.choice((-1, 1)) if n > 2 else 1
        self.side = 1 if self.open else self.side            # the next one always comes from the right
        self.turn = rng.uniform(0, 6.28)
        self.low = rng.uniform(.75, 1.35)                    # every video has its own height of the camera
        v = ["along", "above", "under"] if sum(D.A[k]["kind"] == "hole" for k in keys) < 4 else ["front", "above", "under"]      # every wide shot is seen from another place (along the row black holes would cover each other)
        self.round = sum(D.A[k]["kind"] in ("star", "gas", "ice", "earth", "air", "exo") for k in keys) > .4 * n
        rng.shuffle(v)
        self.views = [v[i % 3] for i in range(len(self.wide))]
        q = [rng.uniform(.55, 1.0) * (-1) ** i for i in range(n)]
        self.stop = [(.36 * a, rng.choice((.42, .9, 1.5, 2.5)) if n > 6 else 1.0, rng.uniform(.93, 1.06)) for a in q]      # and every thing from its own side and height
        self.spin = [rng.uniform(0, 360) if k not in ("earth",) else 215 for k in keys]
        if "pluto" in keys and metric != "day":              # its famous heart looks at us while the camera rests
            self.spin[keys.index("pluto")] = (260 - .35 * FPS * (self.t[keys.index("pluto")] + 3.0)) % 360
        for i, k in enumerate(keys):
            if self.open:                                    # open space is calm: only the music, and a deep breath when a new kind of thing comes
                if i and i - 1 in self.groups:
                    self.say((self.t[i] - 1.2) * FPS, "swell")
                continue
            self.say(max(0, (self.t[i] - .15)) * FPS, "voice", k)
            if i:
                self.say((self.t[i] - self.go * pace[i] * .8) * FPS, "whoosh", min(1.0, .3 + .2 * math.log10(self.r[i] / self.r[i - 1] + 1)))

    def group(self, a, b, k):
        """-> place and size of a view that shows the things a..b side by side"""
        lo, hi = self.x[a] - self.r[a], self.x[b] + self.r[b] * see(self.keys_[b])
        L = max((hi - lo) / self.WIDE, self.r[b] * .80) * k * 1.12
        if self.open:
            L *= 1.14
        return (max(hi - self.WIDE * .5 * L * .97, (lo + hi) / 2), L)              # a short row stands in the middle

    def breaks(self, keys):
        """{last of a group: first of the group}"""
        kind = lambda k: D.A[k].get("sort") or next((i for i, g in enumerate(GROUP) if D.A[k]["kind"] in g[1]), -1)            # noqa: E731
        o, a = {}, 0
        for i in range(1, len(keys)):
            far = self.r[i] / self.r[a] > 400
            if (kind(keys[i]) != kind(keys[i - 1]) and i - a >= 5) or i - a >= 8 or (far and i - a >= 5):
                o[i - 1] = max(a, i - 9)
                a = i
        return {k: v for k, v in o.items() if k < len(keys) - 3}

    def at(self, f):
        """-> place and size of the view: the zoom follows the exact path, so nothing jumps"""
        t = f / FPS
        i = 0
        while i < len(self.P) - 2 and t >= self.P[i + 1][0]:
            i += 1
        (t0, x0, L0, n0), (t1, x1, L1, n1) = self.P[i], self.P[i + 1]
        u = float(np.clip((t - t0) / max(1e-6, t1 - t0), 0, 1))
        e = u if abs(math.log(L1 / L0)) < .09 and abs(x1 - x0) < .2 * L0 else float(ease(u))                  # slow drift, or a soft step
        L = L0 * (L1 / L0) ** e
        k = (L - L0) / (L1 - L0) if abs(L1 / L0 - 1) > .05 else e
        return x0 + (x1 - x0) * k, L, n0 + (n1 - n0) * e

    def space(self, f, L, at, B, s, big):
        """dust, and haze in the colours of the thing we look at; a star lights the space around it"""
        i = int(np.clip(round(at), 0, len(self.keys) - 1))
        a, b = tint(self.keys[int(at)]), tint(self.keys[min(int(at) + 1, len(self.keys) - 1)])
        e = float(ease(np.clip(at - int(at), 0, 1)))
        c = [p + (q - p) * e for p, q in zip(a, b)]
        v = [(q / 255) ** 2.2 for q in self.look["accent"]]
        o = dict(kind="haze", seed=self.haze, time=f / FPS, color=[.050 * q for q in c], color2=[.026 * q for q in v])
        if big and big[2] > .25:
            o["sun"] = (big[0], big[1], [q * min(1.0, big[2]) for q in big[3]])
        return [("light", o), ("light", dict(kind="dust", zoom=-math.log(L), drift=.10 * math.sin(f / FPS * .05), power=1.0))]

    def frame(self, f):
        f = self.warp(f)
        x0, L, at = self.at(f)
        B, s, big = [], self.side, None
        up = 1.02 if self.open else 0
        for k, x, r, sp, no in zip(self.keys, self.x, self.r, self.spin, self.gone):
            q, c = r / L, (x - x0) / L
            w = .35 if self.metric != "day" else 360 / D.A[k]["day"] / FPS              # the real turn: one second = one hour
            if q < max(no, 3e-4 if D.A[k]["kind"] != "thing" else 3e-3) or c < -60 or c - q * 3 > 60:
                continue
            if self.open and (abs(c) - q > 14 or D.A[k].get("light") and q > 30):
                continue
            z = q * {"saturn": 1.12}.get(k, 1.0)
            if D.A[k]["kind"] == "hole":
                z = q * 2.6
            if self.open:                                    # all middles on one line, no floor
                z = up
                if D.A[k]["kind"] == "star" and abs(c) < 4 and q < 9 and (big is None or q > big[1]):
                    big = ((s * c, 0, z), q, q, tint(k))
            B.append(body(k, (s * c, 0, z), q, sp + f * w, 12 if k == "saturn" else ((-14, 10, -5, 16)[len(k) % 4], -12 - len(k) * 5 % 8) if self.open and D.A[k]["kind"] == "hole" else None, lean=8 if k == "saturn" else 0))
        a = math.sin(f / FPS * .22) * .35
        t = f / FPS                                          # the camera walks around the row: now from the left, now from the right, now low, now high
        (y, h, d), lz = self.view(at), 1.28
        y += .07 * math.sin(t * .31)
        if self.cut is None and t < self.t[0]:
            y, h, d = self.stop[0]
        if self.cut and t < self.cut:                        # the giant of the start is seen from low down
            y, h, d = .25 * s, .55, 1.0
        for (a0, b0), v in zip(self.wide, self.views):
            w = float(ease(np.clip((t - a0) / 3.0, 0, 1)) * ease(np.clip((b0 - t) / 3.2, 0, 1)))
            if w > 0:
                u = (t - a0) / (b0 - a0) - .5
                b = self.round                               # big balls stand close: from too far along the row they would cover each other
                V = {"along": (-s * ((.34 if self.open else .56 if b else .98) + .18 * u), (2.3 if b else 1.25) + .5 * u, 1.06, 1.20), "front": (.9 * u, 1.5, 1.04, 1.28), "above": (.5 * u, 6.1 - .9 * u, .98, .55), "under": (.75 * u, .30, .98, 1.75)}[v]
                y, h, d, lz = (p + (q - p) * w for p, q in zip((y, h, d, lz), V))
        R_ = math.sqrt(max(9.0, (9.35 * d) ** 2 - h * h)) if h > 3 else 9.35 * d
        cam = dict(pos=(R_ * math.sin(y) + .2 * s, -R_ * math.cos(y), h), look=(s * .25, 0, lz), fov=36)
        if self.open:
            cam = dict(pos=(0, -9.35, 1.25 + .05 * math.sin(t * .17)), look=(0, 0, 1.27), fov=36)
            if self.tall:
                m = s * self.middle(x0, L, at)
                cam = dict(pos=(a * .4 + m, -9.6, 1.5), look=(m, 0, 1.30), fov=50)
            return dict(balls=B + self.space(f, L, at, B, s, big), cam=cam, env=self.env(f, floor=0, light=(-.55 * s, -.74, .38), glow=(0, 0, 0), sky=.85, stars=.85, sun=1.95, ambient=.016))
        if self.tall:
            cam = dict(pos=(a * .4, -7.6, 1.6), look=(-s * .3, 0, 1.15), fov=50)
        g = self.look["floorcol"]                            # a clean black stage with a trace of the colour of this video
        m = max(max(g), 1e-6)
        fl = tuple(.015 + .007 * c / m for c in g)
        return dict(balls=B, cam=cam, env=self.env(f, light=(-.50 * s, -.80, .46), floorcol=fl, mirror=.42, glow=(0, 0, 0), sky=.34, stars=.30, sun=1.8, fade=45.0))

    def middle(self, x0, L, at):
        """an upright picture is narrow: the camera looks exactly at the thing that fills it"""
        w, m = .0012, .0012 * .95
        for i, (x, r) in enumerate(zip(self.x, self.r)):
            c = (x - x0) / L
            if abs(c) < 12:
                g = math.exp(-2.2 * math.log(r / L / .85) ** 2 - (c / 5) ** 2) * (math.exp(-((i - at) / .42) ** 2) + .02)
                w, m = w + g, m + g * c
        return m / w

    def view(self, at):
        """side, height and distance of the camera: it goes softly from the place of one thing to the place of the next"""
        i = int(np.clip(at, 0, len(self.stop) - 1))
        j = min(i + 1, len(self.stop) - 1)
        return [a + (b - a) * float(ease(np.clip(at - i, 0, 1))) for a, b in zip(self.stop[i], self.stop[j])]

    def dark(self, f):
        t = f / FPS
        if self.H:                                           # a very short dark moment between the previews, a longer one before the video begins
            k = min([abs(t - q[0]) for q in self.hook[1:]] or [9])
            return min(1.0, .25 + k / .10, abs(t - self.H) / .5)
        return float(np.clip(abs(t - self.cut) / .45, 0, 1)) if self.cut else 1.0

    def labels(self, f):
        hook, f = f < self.H * FPS, self.warp(f)
        x0, L, at = self.at(f)
        out = []
        for i, (k, x, r) in enumerate(zip(self.keys, self.x, self.r)):
            q, c, h = r / L, (x - x0) / L, D.A[k]["kind"] == "hole"
            a = float(np.clip((at - i + .55) * 3.2, 0, 1))
            if self.cut and f < self.cut * FPS:              # the start: only the name of the first thing and of the giants
                t = f / FPS
                a = float(np.clip((1.9 - t) * 2.5, 0, 1)) if i == self.first else float(np.clip((t - self.cut + 2.6) * 1.8, 0, 1)) if i >= len(self.keys) - 2 else 0
            elif self.cut is None and f < self.t[0] * FPS:   # the long fall at the start: the names go softly
                a = max(a * float(np.clip((3.6 - f / FPS) * 1.2, 0, 1)), float(np.clip((f / FPS - self.t[0] + .9) * 1.6, 0, 1)) if i == 0 else 0)
            if q * see(k) > .045 and a > 0 and abs(c) < 12:
                if self.open:                                # the thing we look at: what it is, its size, and how many Earths or Suns that is
                    near = now = float(np.clip(1.5 - abs(at - i) * 2.6, 0, 1))
                    if self.home and f / FPS > self.home[1] - 4:
                        near = now = float(np.clip((f / FPS - self.home[1]) * 1.4, 0, 1)) if i == self.home[0] else now * float(np.clip(self.home[1] - 2.4 - f / FPS, 0, 1))
                        if i > self.home[0]:
                            a *= float(np.clip(self.home[1] + .5 - f / FPS, 0, 1))
                    now *= 0 if hook else 1
                    top = 1.06 + q * (3.3 if h else 1.06 if D.A[k]["kind"] != "thing" else 1.02)
                    left = not self.tall
                    if left:                                 # the name stands at the upper left of the thing
                        b = q * (3.0 if h else 1.0 if D.A[k]["kind"] != "thing" or not D.A[k].get("light") else 1.02)
                        wide = .62 * min(.44, .40 * q * see(k) + .02) * len(D.A[k]["name"]) * .93
                        c, top = c - max(1.80 * b, .62 * b + wide), 1.02 + .76 * b
                    out.append(dict(p=(self.side * c, 0, top), size=min(.44, .40 * q * see(k) + .02), name=D.A[k]["name"], sub="" if hook else text(k, self.metric) if self.metric else D.big(D.A[k]), tag=compare(k) if now > 0 and not self.metric else "",
                                    near=near, what=D.A[k]["tag"] if now > 0 and not D.A[k].get("artist") or D.A[k]["kind"] == "dwarf" and now > 0 else "", now=now, a=a, strong=.66, hot=True))
                    continue
                top = q * (6.1 if h else 2.10 if k != "saturn" else 2.16) if D.A[k]["kind"] != "thing" else q * tip(k)
                out.append(dict(p=(self.side * c, 0, top), size=min(.34, .36 * q * see(k) + .02), name=D.A[k]["name"], sub=text(k, self.metric) if self.metric else D.big(D.A[k]), tag="", a=a, strong=.62, thin=True))
        half = lambda o: .335 * o["size"] * max(len(o["name"]), .6 * len(o["sub"]))                            # noqa: E731
        if self.open and not self.tall:                      # the name of the thing we look at is always complete and never gets smaller: the older ones give way
            for o in out:
                o["p"] = (o["p"][0] + max(0.0, -5.12 + half(o) - o["p"][0]) * o["near"], 0, o["p"][2])
            for p, o in list(zip(out, out[1:]))[::-1]:
                m = (abs(o["p"][0] - p["p"][0]) * .95 - half(o)) / half(p)
                if m < 1:
                    m = 1 - (1 - max(m, 0.0)) * o["a"]
                    p["size"], p["a"] = p["size"] * max(m, .5), p["a"] * float(np.clip((m - .36) / .14, 0, 1))
            return [o for o in out if o["a"] > 0]
        near = 1.0
        for (a0, b0), v in zip(self.wide, self.views):       # seen along the row the names stand closer
            if v == "along" and a0 < f / FPS < b0:
                near = 1 - .5 * float(ease(np.clip((f / FPS - a0) / 3.0, 0, 1)) * ease(np.clip((b0 - f / FPS) / 3.2, 0, 1)))
        for p, o in zip(out, out[1:]):                       # two long names side by side get smaller until both fit
            m = abs(o["p"][0] - p["p"][0]) * .96 * near / (half(p) + half(o))
            if m < 1:
                p["size"], o["size"] = p["size"] * max(m, .6 * near), o["size"] * max(m, .6 * near)
        return out

    def hud(self, f):
        out = [("preview", "PREVIEW", float(np.clip(f / 6, 0, 1) * np.clip((self.H * FPS - f) / 12 - .5, 0, 1)))] if self.hook and f < self.H * FPS else []
        if out or self.cut and f < self.cut * FPS:           # the word over the best moments; the explanations begin with the video
            return out
        if self.metric:
            if f < (self.t[0] + .5) * FPS:
                return out
            return [("unit", *meaning(self.metric), 1.0, self.side if self.open else -1)]
        at = self.at(f)[2]
        i = int(np.clip(round(at), 0, len(self.keys) - 1))
        now, a = unit(self.keys[i]), float(np.clip(1.5 - abs(math.log(self.r[i] / self.at(f)[1])) * .45, 0, 1))      # not while the picture flies back to small things
        for n in (i - 1, i + 1):                             # it changes softly when the next unit is needed
            if 0 <= n < len(self.keys) and unit(self.keys[n]) != now:
                a = min(a, float(np.clip((.5 - (at - i) * (n - i)) * 7, 0, 1)))
        return [("unit", *now, a * float(np.clip(f / FPS - self.H - .8, 0, 1)), self.side if self.open else -1)] if now else []


def unit(k):
    """what the unit of this thing means, in numbers everybody can imagine -> (the unit, a short comparison) or None"""
    q = D.A[k]
    km, ly = q["km"], q["km"] / LYKM
    if ly >= 9e4:
        return "1 light-year = 9,460,000,000,000 km", "Milky Way = 100,000 light-years"
    if ly >= .1:
        return "1 light-year = 9,460,000,000,000 km", "How far light flies in one year"
    if km >= 1e9:
        return "1 billion km = 1,000,000,000 km", "Light needs 56 minutes"
    if km >= 1e6:
        return "1 million km = 1,000,000 km", "25 times around the Earth"
    if km >= 300:
        return ("Earth = 12,756 km", "") if k != "earth" else None
    m = km * 1000
    for lim, a, b in ((1e-12, "1 femtometer = 0.000000000001 mm", ""), (1e-9, "1 picometer = 0.000000001 mm", ""), (1e-6, "1 nanometer = 0.000001 mm", "A hair = 80,000 nanometers"), (1e-3, "1 micrometer = 0.001 mm", "A hair = 80 micrometers")):
        if m < lim:
            return a, b
    return ("1 floor of a house = 3 m", "") if 10 <= m < 1000 and q["kind"] == "thing" else None


MEANING = dict(jump="How high you jump there", g="How strong a world pulls you down", esc="The speed you need to fly away", v="The speed on the way around", year="One trip around", day="One full turn", mass="5,970,000,000,000,000,000,000,000 kg")


def meaning(m):
    """the same for a video about speed, gravity, heat ...: the number of the Earth, or a thing everybody knows"""
    o = dict(ly=("1 light-year = 9,460,000,000,000 km", "How far light flies in one year"), rho=("Water = 1 g/cm³", "Less than 1 would float"), heat=("Water boils at 100°C", "Earth = 15°C"),
             temp=("Iron melts at 1,538°C", ""), holes=("1 Sun = 333,000 Earths", "Mass"), tons=("1 ton = 1,000 kg", ""), load=("1 ton = 1,000 kg", "Carried to orbit"),
             au=("Earth = 150 million km", "Distance from the Sun"), moid=("Moon = 0.38 million km", "Distance from the Earth"), first=("Year of the first flight", ""))
    return o.get(m) or ("Earth = " + ("1 year" if m == "year" else text("earth", m)), MEANING.get(m, ""))


def val(k, m):
    return abs(D.A[k]["day"]) if m == "day" and D.A[k].get("day") else None if m == "day" else D.value(k, m)


def text(k, m):
    """a true number in words"""
    v = val(k, m)
    if m == "day":
        return f"{v:.1f} hours" if v < 48 else f"{v / 24:,.1f} days"
    if m == "first":
        return f"{v:.0f}"
    if m in ("tons", "load"):
        return f"{v * 1000:,.0f} kg" if v < 1 else f"{v:,.0f} tons" if v >= 30 else f"{v:,.2f}".rstrip("0").rstrip(".") + " tons"
    if m == "holes":
        return f"{v / 1e9:,.1f}".removesuffix(".0") + " billion Suns" if v >= 1e9 else f"{v / 1e6:,.0f} million Suns" if v >= 9.5e6 else f"{v / 1e6:,.1f}".removesuffix(".0") + " million Suns" if v >= 1e6 else f"{v:,.0f} Suns" if v >= 30 else f"{v:,.1f} Suns"
    if m == "ly" and v >= 1e6:
        return f"~{v / 1e9:,.1f} billion light-years" if v >= 1e9 else f"~{v / 1e6:,.1f} million light-years" if v < 2e7 else f"~{v / 1e6:,.0f} million light-years"
    if m == "ly" and v >= 1e5:
        return f"~{v:,.0f} light-years"
    if m == "esc" and v < .1:
        return f"{v * 3600:,.0f} km/h" if v * 3600 >= 1.5 else f"{v * 3600:.1f} km/h"
    if m in ("v", "esc"):
        return f"{v * 3600:,.0f} km/h"
    if m == "year" and v < 1:
        return f"{v * 365.25:,.1f} days" if v * 365.25 < 20 else f"{v * 365.25:,.0f} days"
    return D.show(v, D.METRIC[m][3], D.METRIC[m][2])


class Drop(Scene):
    """the same ball falls 100 m on every world, with its real gravity"""
    H, M = 3.3, 100.0

    def __init__(self, keys, look, title, rng):
        keys = [k for k in keys if D.A[k].get("g") and D.A[k]["kind"] != "hole"]
        rng.shuffle(keys)
        keys = keys[:8]
        self.t0, slow = 2.2, max(math.sqrt(200 / D.A[k]["g"]) for k in keys)
        self.rate = max(1.0, slow / 15)
        super().__init__(keys, look, title, self.t0 + slow / self.rate + 4.2)
        self.r = .70
        for k in keys:
            T = math.sqrt(2 * self.M / D.A[k]["g"]) / self.rate
            self.say((self.t0 + T) * FPS, "land", k)
        self.say((self.t0 - .1) * FPS, "go")

    def x(self, i):
        return (i - (len(self.keys) - 1) / 2) * 1.55

    def high(self, k, f):
        """height of the ball over the ground, in metres, and the time shown"""
        t, g = max(0.0, f / FPS - self.t0) * self.rate, D.A[k]["g"]
        T = math.sqrt(2 * self.M / g)
        if t < T:
            return self.M - g * t * t / 2, t, False
        u, v = t - T, g * T * .42
        for _ in range(4):                                   # it jumps a few times
            d = 2 * v / g
            if u < d:
                return v * u - g * u * u / 2, T, True
            u, v = u - d, v * .42
        return 0.0, T, True

    def frame(self, f):
        B, bx = [], []
        for i, k in enumerate(self.keys):
            r = self.r * (.72 if k == "saturn" else 1)
            B.append(body(k, (self.x(i), 0, self.r), r, 40 + f * .2 + 37 * i, 12 if k == "saturn" else None))
            h = self.high(k, f)[0] / self.M * self.H
            z = self.r + r + .18 + h
            B.append(R.ball((self.x(i), 0, z), .18, None, R.METAL, color=(1, .78, .30)))
            B.append(R.ball((self.x(i), 0, z), .28, None, R.GLOW, color=(1, .7, .25), power=.10))
        e = float(ease(f / self.frames * 1.2))
        w = max(4.4, 1.55 * len(self.keys) * .52)
        d = w / (math.tan(math.radians(19)) * 16 / 9) * 1.05 + .6
        return dict(balls=B, boxes=bx, cam=dict(pos=(.8 - 1.6 * e, -d, 2.1), look=(0, 0, 1.55 + .75 * max(self.high(k, f)[0] for k in self.keys) / self.M), fov=38), env=self.env(f, mirror=.18))

    def labels(self, f):
        out = []
        for i, k in enumerate(self.keys):
            h, t, down = self.high(k, f)
            out.append(dict(p=(self.x(i), 0, -.02), size=.31, strong=1.15, name=D.A[k]["name"], sub=f"{t:.1f} s" if down else "", tag="", hot=False, a=1.0, below=True))
        return out

    def hud(self, f):
        return []


class Spin(Scene):
    """all worlds turn at their real speed: 1 second = 1 hour"""

    def __init__(self, keys, look, title, rng):
        keys = [k for k in keys if D.A[k].get("day")]
        keys.sort(key=lambda k: abs(D.A[k]["day"]))
        fast = abs(D.A[keys[0]]["day"])
        self.rate = 1.0 if fast > 7 else .5
        if fast > 30:
            self.rate = 10.0
        super().__init__(keys, look, title, 21)
        for i, k in enumerate(keys):
            d = abs(D.A[k]["day"]) / self.rate
            for n in range(1, int(20 / d) + 1):
                self.say(n * d * FPS, "tick", i)
        self.say(6, "voice", keys[0])
        self.say(300, "voice", keys[-1])

    def pos(self, i):
        n = len(self.keys)
        if n <= 5:
            return ((i - (n - 1) / 2) * 2.5, 0, 1.0)
        c = (n + 1) // 2                                     # two rows
        row = i // c
        m = c if row == 0 else n - c
        return ((i - row * c - (m - 1) / 2) * 2.7, 0, 3.65 if row == 0 else 1.0)

    def frame(self, f):
        B = []
        for i, k in enumerate(self.keys):
            q = D.A[k]
            a = 360 * (f / FPS) * self.rate / q["day"]
            B.append(body(k, self.pos(i), .62 if k == "saturn" else .86, a + 200, q.get("tilt", 0)))
        two = len(self.keys) > 5
        w = max(p[0] for p in map(self.pos, range(len(self.keys)))) + 1.6
        d = max(w / (math.tan(math.radians(18)) * 16 / 9), 9.6 if two else 6.4) * 1.12
        s = math.sin(f / self.frames * math.pi - 1.57)
        return dict(balls=B, cam=dict(pos=(s * 1.3, -d, 2.6 if two else 1.6), look=(0, 0, 2.55 if two else 1.45), fov=36), env=self.env(f))

    def labels(self, f):
        out = []
        for i, k in enumerate(self.keys):
            x, y, z = self.pos(i)
            d = abs(D.A[k]["day"])
            out.append(dict(p=(x, 0, z + 1.0), size=.36 if len(self.keys) <= 5 else .29, name=D.A[k]["name"], sub=f"{d:.0f} hours" if d < 48 else f"{d / 24:,.0f} days", tag="", a=1.0))
        return out

    def hud(self, f):
        return [("clock", f"{f / FPS * self.rate:.0f} hour" + ("" if round(f / FPS * self.rate) == 1 else "s"))]


class Race(Scene):
    """planets race over the distance Earth - Moon with their real orbital speeds"""
    KM = 384400.0

    def __init__(self, keys, look, title, rng):
        keys = [k for k in keys if D.A[k].get("v") and D.A[k]["kind"] != "star"]
        rng.shuffle(keys)
        keys = keys[:8]
        self.v = [D.A[k]["v"] for k in keys]
        self.end = 40.0
        self.t0, best = 2.4, max(self.v)
        self.T = 20.0                                        # seconds until the winner is there
        super().__init__(keys, look, title, self.t0 + self.T + 7.5)
        self.speed = [v / best * self.end / self.T for v in self.v]
        self.sec = self.KM / best / self.T                   # real seconds in one second of the video
        self.say(6, "count")
        self.say((self.t0 - .05) * FPS, "go")
        for i, q in enumerate(self.speed):
            t = self.t0 + self.end / q
            if t * FPS < self.frames - 5:
                self.say(t * FPS, "finish", keys[i])

    def xs(self, f):
        t = max(0.0, f / FPS - self.t0)
        return [q * t if q * t < self.end else self.end + 2.4 * (1 - math.exp(-(q * t - self.end) / 2.4)) for q in self.speed]      # behind the line they roll out

    def frame(self, f):
        n, X, B = len(self.keys), self.xs(f), []
        for i, k in enumerate(self.keys):
            r = .40 if k != "saturn" else .30
            a = math.degrees(X[i] / .40)
            y = (i - (n - 1) / 2) * 1.0
            B.append(body(k, (X[i], y, .40), r, 0, rot=R.turn(a, 60 + 30 * i, 0) if k != "saturn" else R.turn(14, a, 0)))
        lead, s = min(max(X), self.end + 1.0), sorted(X)
        mid = lead - min(5.5, .5 * (lead - s[-2]))
        out = float(ease((f / FPS - self.t0 - self.T + 1.6) / 4.0))          # at the end we look over the whole track
        span = lead - s[-2]
        back = 7.2 + min(6.5, .60 * span)
        p = np.array([mid - back * .62, -n * .5 - back * .72, 1.05 + back * .16])
        l = np.array([mid + 1.1, 0, .95])
        p2, l2 = np.array([self.end + 9.4, -n * .5 - 2.4, 3.3]), np.array([self.end - 5.0, .4, 0.0])
        p, l = p + (p2 - p) * out, l + (l2 - l) * out
        c = [x / 255 * .9 for x in self.look["accent"]]
        B.append(body("sun", (mid + 150, 122, 20), 10, f * .05))              # far away on the horizon
        return dict(balls=B, cam=dict(pos=p, look=l, fov=40 + 5 * out), env=self.env(f, lanes=n, lane=1.0, lanecol=c, start=-.6, finish=self.end, fade=90.0))

    def labels(self, f):
        X, n = self.xs(f), len(self.keys)
        order = sorted(range(n), key=lambda i: -X[i])
        out = []
        for i, k in enumerate(self.keys):
            y = (i - (n - 1) / 2) * 1.0
            out.append(dict(p=(X[i], y, .98), size=.30, name=D.A[k]["name"], sub="", tag="", a=1.0, low=.022))
        return out

    def hud(self, f):
        t = max(0.0, f / FPS - self.t0) * self.sec
        return [("clock", f"{int(t // 3600)} h {int(t % 3600 // 60):02d} min")]


class Tower(Scene):
    """a number becomes a tower: all grow together, everyone stops at its own value"""

    def __init__(self, keys, metric, look, title, rng):
        keys = [k for k in keys if D.value(k, metric) is not None]
        rng.shuffle(keys)
        keys = keys[:8]
        if len(keys) > 5:
            keys.sort(key=lambda k: D.value(k, metric))
        self.m, self.v = metric, [D.value(k, metric) for k in keys]
        self.grow, self.t0 = 12.0, 2.0
        super().__init__(keys, look, title, self.t0 + self.grow + 5.0)
        lo, hi = min(self.v), max(self.v)
        self.low, self.top = min(0.0, lo), hi
        self.rng = self.top - self.low
        self.H = 4.4 if len(keys) > 3 else 3.6
        for k, v in zip(keys, self.v):
            self.say((self.t0 + self.grow * self.when(v)) * FPS, "stop", k, (v - self.low) / self.rng)
        self.say(self.t0 * FPS, "rise", self.grow)
        self.say((self.t0 + self.grow + .25) * FPS, "voice", keys[int(np.argmax(self.v))])

    def when(self, v):
        return max(.02, ((v - self.low) / self.rng) ** .62)  # small numbers need time too

    def number(self, v, done, dig, unit):
        if self.m == "moons":
            return f"{int(v)} moon" + ("" if int(v) == 1 else "s")
        if done and unit in ("years", "Earths") and f"{v:.1f}" == "1.0":
            return "1 " + unit[:-1]
        return D.show(v, dig, unit) if done else f"{v:,.{dig}f}"

    def now(self, f):
        u = np.clip((f / FPS - self.t0) / self.grow, 0, 1)
        return self.low + self.rng * float(u) ** (1 / .62)

    def x(self, i):
        return (i - (len(self.keys) - 1) / 2) * 1.5

    def frame(self, f):
        q, B, bx = self.now(f), [], []
        ac = [(c / 255) ** 2.2 for c in self.look["accent"]]
        for i, k in enumerate(self.keys):
            h = (min(q, self.v[i]) - self.low) / self.rng * self.H + .06
            done = q >= self.v[i]
            bx.append(R.box((self.x(i) - .42, -.42, 0), (self.x(i) + .42, .42, h), [.06 + .10 * c for c in ac], [c * (1.3 if done else .5) for c in ac], .30))
            r = .46 if k != "saturn" else .36
            B.append(body(k, (self.x(i), 0, h + .47), r, 200 + f * .5, 14 if k == "saturn" else None, lean=6 if k == "saturn" else 0))
        n, t = len(self.keys), f / self.frames
        up = max((min(q, v) - self.low) / self.rng * self.H for v in self.v)
        w = max(2.7, n * .84)
        d = max(w / (math.tan(math.radians(19)) * 16 / 9), (max(up, 1.2) + 2.5) / (2 * math.tan(math.radians(19)))) * 1.04 + .7
        s = (t - .5) * 2
        a = math.atan2(-s * d * .22, d) - math.radians(27)     # the Sun far away, always in the upper left corner
        B.append(body("sun", (s * d * .22 + 170 * math.sin(a), 170 * math.cos(a), 46), 17, f * .05))
        return dict(balls=B, boxes=bx, cam=dict(pos=(s * d * .22, -d, 1.0 + up * .42), look=(0, 0, .62 + max(up, 1.0) * .50), fov=38), env=self.env(f))

    def labels(self, f):
        q, out = self.now(f), []
        name, _, unit, dig, _ = D.METRIC[self.m]
        for i, k in enumerate(self.keys):
            v = min(q, self.v[i])
            h = (v - self.low) / self.rng * self.H + .06
            done = q >= self.v[i]
            out.append(dict(p=(self.x(i), 0, h + 1.02), size=.34, name=D.A[k]["name"], sub=self.number(v, done, dig, unit), tag="", hot=done, a=1.0))
        return out

    def hud(self, f):
        return [("note", "You on Earth: 70 kg")] if self.m == "kg" else [("note", "Water = 1")] if self.m == "rho" else []


class Light(Scene):
    """a ray of light leaves the Sun: the clock shows when it arrives"""

    def __init__(self, keys, look, title, rng, leg=4.0):
        keys = [k for k in keys if D.A[k].get("au")]
        keys.sort(key=lambda k: D.A[k]["au"])
        self.min = [D.A[k]["au"] * 1e6 / 299792.458 / 60 for k in keys]
        self.t0, self.leg = 3.0, leg
        super().__init__(keys, look, title, self.t0 + self.leg * len(keys) + 3.6)
        self.r = [.44 + .22 * math.log10(D.A[k]["km"] / 2000) for k in keys]
        self.px = [5.4 + 4.1 * i for i in range(len(keys))]
        self.say(4, "voice", "sun")
        self.say(self.t0 * FPS, "go")
        for i, k in enumerate(keys):
            self.say((self.t0 + self.leg * (i + 1)) * FPS, "arrive", k)

    def at(self, f):
        u = (f / FPS - self.t0) / self.leg
        if u <= 0:
            return 1.6, 0.0, 0.0
        i = int(min(u, len(self.px) - 1e-6)) if u < len(self.px) else len(self.px) - 1
        e = min(1.0, u - i)
        a, b = (1.6, 0.0) if i == 0 else (self.px[i - 1], self.min[i - 1])
        over = min(3.0, max(0.0, u - len(self.px)) * 3.0)
        return a + (self.px[i] - a) * e + over, b + (self.min[i] - b) * e, u

    def frame(self, f):
        x, _, u = self.at(f)
        B = [body("sun", (-1.4, 1.2, 2.6), 2.6, f * .1)]
        for i, k in enumerate(self.keys):
            B.append(body(k, (self.px[i], 1.0, self.r[i] + (.12 if k == "saturn" else 0)), self.r[i], 200 + f * .4, 14 if k == "saturn" else None))
        if u > 0:
            for j in range(9):                               # the light and its tail
                B.append(R.ball((x - j * .20, -.35, .62), .11 - .009 * j, None, R.GLOW, color=(1, .93, .62), power=2.2 * .66 ** j))
        cx = min(max(1.3, x + .55), self.px[-1] + .9)
        e = float(ease((f / FPS - self.t0 + 1.2) / 3.6))
        pos = np.array([1.8, -10.5, 2.4]) * (1 - e) + np.array([cx - 1.6, -8.2, 1.9]) * e
        look = np.array([.6, 0, 2.0]) * (1 - e) + np.array([cx + .1, 0, 1.15]) * e
        return dict(balls=B, cam=dict(pos=pos, look=look, fov=40), env=self.env(f, light=(-.72, -.62, .40), lanes=1, lane=.70, lanecol=(.05, .045, .03), start=1.5, finish=self.px[-1] + 30, fade=40.0))

    def labels(self, f):
        u, out = self.at(f)[2], []
        for i, k in enumerate(self.keys):
            a = float(np.clip((u - i - .35) * 4, 0, 1))
            if a > 0:
                m = self.min[i]
                t = f"{int(m)} min {round(m % 1 * 60):02d} s" if m < 60 else f"{int(m // 60)} h {int(m % 60):02d} min"
                out.append(dict(p=(self.px[i], 1.0, self.r[i] * (2 if k != "saturn" else 2.3) + .16), size=.36, name=D.A[k]["name"], sub=t if u >= i + 1 else "", tag="", hot=u >= i + 1, a=a))
        if u < .8:
            out.append(dict(p=(-1.4, 1.2, 5.45), size=.42, name="Sun", sub="", tag="", a=float(np.clip(1 - u, 0, 1))))
        return out

    def hud(self, f):
        s = self.at(f)[1] * 60
        return [("clock", f"{int(s // 3600)}:{int(s % 3600 // 60):02d}:{int(s % 60):02d}"), ("unit", "Light = 300,000 km every second", "", float(np.clip(f / FPS - 2.6, 0, 1)), -1)]


class Sky(Scene):
    """what if another world was as near as our Moon? Real size in the sky, 384,400 km away"""

    def __init__(self, keys, look, title, rng, leg=6.6):
        keys = sorted([k for k in keys if D.A[k]["kind"] not in ("star", "hole", "exo")], key=lambda k: D.A[k]["km"])
        if "moon" not in keys:
            keys = ["moon"] + keys
        self.leg = leg
        super().__init__(keys, look, title, self.leg * len(keys) + .6)
        self.flip = rng.choice((-1, 1))
        for i, k in enumerate(keys):
            self.say((i * self.leg + .5) * FPS, "voice", k)

    def put(self, f, i):
        """height of world i over the sea (degrees) at picture f"""
        t = f / FPS - i * self.leg
        r = math.degrees(math.asin(min(.95, D.A[self.keys[i]]["km"] / 2 / 384400))) * reach(self.keys[i]) ** .5
        up, last = 3.4 + r * 1.02, i == len(self.keys) - 1
        a = ease((t + (.9 if i else 0)) / 3.2)
        b = 0 if last else ease((t - self.leg + 1.5) / 2.9)
        return -r * 1.2 - 2 + (up + r * 1.2 + 2) * float(a) + .22 * t, r, float(b), t

    def frame(self, f):
        B = []
        for i, k in enumerate(self.keys):
            t = f / FPS - i * self.leg
            if t < (-.9 if i else 0) or t > self.leg + 1.6:
                continue
            h, r, gone, _ = self.put(f, i)
            az = self.flip * (2.0 - .35 * t + 62 * gone ** 1.6)
            q, d = math.radians(h), 3844.0
            B.append(body(k, (d * math.cos(q) * math.sin(math.radians(az)), d * math.cos(q) * math.cos(math.radians(az)), d * math.sin(q) + 3), D.A[k]["km"] / 200, 215 + f * .10, 20 if k == "saturn" else None, lean=-14 if k == "saturn" else 0))
        s = -self.flip * .50
        bx = [R.box((s * 13 - 7, 58, -1), (s * 13 + 9, 70, .9), (.010, .011, .014), (0, 0, 0), .02), R.box((s * 13 - .7, 62, .9), (s * 13 + .7, 63.4, 6.6), (.20, .20, .21), (0, 0, 0), .05), R.box((s * 13 - .72, 61.98, 2.6), (s * 13 + .72, 63.42, 3.7), (.24, .03, .03), (0, 0, 0), .05), R.box((s * 13 - .72, 61.98, 4.8), (s * 13 + .72, 63.42, 5.7), (.24, .03, .03), (0, 0, 0), .05),
              R.box((s * 13 - 1.0, 61.7, 6.6), (s * 13 + 1.0, 63.7, 6.9), (.02, .02, .025), (0, 0, 0), .05), R.box((s * 13 - .55, 62.2, 7.7), (s * 13 + .55, 63.2, 8.0), (.02, .02, .025), (0, 0, 0), .05),
              R.box((s * 13 + 3, 62, .9), (s * 13 + 7, 65, 3.0), (.030, .028, .030), (0, 0, 0), .02)]
        i = min(len(self.keys) - 1, int(f / FPS / self.leg))
        z = lambda j: float(np.clip(10 + 3.1 * self.put(0, j)[1], 10.5, 54))
        fov = z(i) if i == 0 else z(i - 1) + (z(i) - z(i - 1)) * float(ease((f / FPS - i * self.leg + 1.0) / 3.4))
        w = .5 + .5 * math.sin(f / FPS * 1.6)
        B += [R.ball((s * 13, 62.6, 7.3), .34, None, R.GLOW, color=(1, .74, .35), power=.8 + 1.6 * w ** 3), R.ball((s * 13 + 4.4, 61.9, 1.9), .20, None, R.GLOW, color=(1, .62, .25), power=1.1)]
        L = self.look["glow"]
        g = [max(a, b * .9) for a, b in zip((.010, .018, .040), L)]
        return dict(balls=B, boxes=bx, cam=dict(pos=(0, 0, 3.0), look=(0, 40, 3.0 + 40 * math.tan(math.radians(.19 * fov))), fov=fov), env=self.env(f, water=1, glow=g, light=(-.62 * self.flip, -.66, .30), sun=1.7, ambient=.004, turn=.7))

    def labels(self, f):
        return []

    def hud(self, f):
        i = min(len(self.keys) - 1, int(f / FPS / self.leg))
        t, k = f / FPS - i * self.leg, self.keys[i]
        a = float(np.clip((t - (2.5 if i == 0 else 1.1)) * 1.5, 0, 1) * np.clip((self.leg + (.1 if i == len(self.keys) - 1 else -.75) - t) * 3, 0, 1))
        return [("name", D.A[k]["name"], D.big(D.A[k]), a)]


class Trip(Scene):
    """one flight through free space without a cut: past every world, in the order of its true distance. The empty way between them is made short"""
    GAP = 20.0

    def __init__(self, keys, look, title, rng, leg=6.6):
        super().__init__(keys, look, title, leg * len(keys) + 1.5)
        n, self.leg = len(keys), leg
        self.r = [self.radius(k) for k in keys]
        s = rng.choice((-1, 1))
        self.side = [s * (-1) ** i for i in range(n)]
        self.turn0 = rng.uniform(0, 6)
        w = [r * (4.6 if D.A[k]["kind"] == "hole" else max(1.0, min(2.3, reach(k)))) for r, k in zip(self.r, keys)]
        self.y = [0.0]
        for i in range(1, n):
            self.y.append(self.y[-1] + self.GAP + 2.2 * (self.r[i] + self.r[i - 1]))
        self.p = [(d * (a * 1.0 + 1.1), y, .10 * a) for d, a, y in zip(self.side, w, self.y)]
        self.back = [3.3 * max(r, a * .66) + 1.3 for r, a in zip(self.r, w)]
        q = np.random.default_rng(rng.randrange(10 ** 6))
        self.dust = q.uniform((-7, 0, -4), (7, 60, 4.5), (46, 3))
        for i, k in enumerate(keys):
            self.say(max(0, i * leg - .2) * FPS, "voice", k)
            if i:
                self.say((i * leg - 1.9) * FPS, "whoosh", .5)

    def radius(self, k):
        q = D.A[k]
        if q["kind"] == "star":
            return 2.1 + .32 * max(-1.0, math.log10(q["suns"]))
        if q["kind"] == "hole":
            return .68
        if q["kind"] == "thing":
            return 3.4
        return .85 + .36 * max(0.0, math.log10(q["km"] / 400))

    def at(self, f):
        """-> place of the camera on its way, number of the world (1.4 = on the way from 1 to 2)"""
        t = f / FPS / self.leg
        i = min(len(self.r) - 1, int(t))
        u = t - i
        a = self.y[i] - self.back[i]
        if i == len(self.r) - 1:
            return a + u * .55, float(i)
        b = self.y[i + 1] - self.back[i + 1]
        g = .9 / self.leg                                    # a slow drift while we look, then the flight
        e = float(ease((u - .46) / .54))
        return a + (b - a) * e + g * self.leg * .5 * (u - e), i + e

    def frame(self, f):
        y, at = self.at(f)
        i = int(min(at, len(self.r) - 1))
        e, t = at - i, f / FPS
        yaw = [math.atan2(p[0] * (.0 if self.tall else .42), b) for p, b in zip(self.p, self.back)]
        if self.tall:
            yaw = [math.atan2(p[0], b) * .95 for p, b in zip(self.p, self.back)]
        w = float(ease(e * 1.6 - .2))
        a = yaw[i] + ((yaw[i + 1] - yaw[i]) * w if e else 0)
        x, z = .25 * math.sin(t * .21), .55 + .2 * math.sin(t * .17)
        B = []
        for k, p, r in zip(self.keys, self.p, self.r):
            if y - 9 - r < p[1] < y + 100:
                B.append(body(k, p, r, 200 + f * .32, 22 if k == "saturn" else None, lean=12 if k == "saturn" else 0))
        for d in self.dust:                                  # fine dust: we feel the speed
            yy = (d[1] - y) % 60
            if .8 < yy < 34:
                B.append(R.ball((d[0], y + yy, d[2]), .011, None, R.GLOW, color=(.8, .88, 1), power=.35 * min(1, yy / 4) * min(1, (34 - yy) / 12)))
        s = self.side[0]
        return dict(balls=B, cam=dict(pos=(x, y, z), look=(x + math.sin(a) * 10, y + math.cos(a) * 10, z - .25 + .10 * w), fov=46 if not self.tall else 62, roll=2.2 * math.sin(t * .13)),
                    env=self.env(f, floor=0, light=(-.62 * s, -.72, .32), sky=3.2, stars=.85, turn=self.turn0 + t * .003, glow=[.45 * c for c in self.look["glow"]], sun=1.8))

    def number(self, k):
        return "0 km" if k == "sun" else D.far(k)

    def hud(self, f):
        i = int(np.clip(round(self.at(f)[1]), 0, len(self.keys) - 1))
        far = any(D.A[k].get("ly") for k in self.keys[:i + 1])
        return [("unit", *(("1 light-year = 9,460,000,000,000 km", "How far light flies in one year") if far else ("Earth = 149,600,000 km", "Distance from the Sun")), float(np.clip(f / FPS - 4.5, 0, 1)), 0)]

    def labels(self, f):
        y, at = self.at(f)
        out = []
        for i, (k, p, r) in enumerate(zip(self.keys, self.p, self.r)):
            d = abs(at - i)
            a = float(np.clip(1.0 - (d - .05) * 9 if at >= i else 1.0 - (d - .03) * 12, 0, 1))
            if a > 0:
                top = r * (2.9 if D.A[k]["kind"] == "hole" else 1.10 if D.A[k]["kind"] != "thing" else .95)
                out.append(dict(p=(p[0], p[1], p[2] + top), size=.10 * self.back[i], strong=.80, name=D.A[k]["name"], sub=self.number(k), tag="", a=a))
        return out


class Walk(Scene):
    """one long walk along a row of glass towers: every world stands on its own number, from the smallest to the largest"""
    STEP = 3.3

    def __init__(self, keys, metric, look, title, rng, leg=4.6):
        keys = sorted([k for k in keys if D.value(k, metric) is not None], key=lambda k: D.value(k, metric))
        self.m, self.v, self.leg = metric, [D.value(k, metric) for k in keys], leg
        super().__init__(keys, look, title, leg * len(keys) + 4.5)
        lo, hi = min(0.0, self.v[0]), self.v[-1]
        self.h = [.10 + 5.2 * ((v - lo) / (hi - lo)) ** .55 for v in self.v]
        self.side = rng.choice((-1, 1))
        for i, k in enumerate(keys):
            self.say(max(0.0, i * leg - .15) * FPS, "voice" if i % 2 == 0 else "stop", k)

    def at(self, f):
        t = f / FPS / self.leg
        i = min(len(self.h) - 1, int(t))
        return i + (float(ease((t - i - .42) / .58)) if i < len(self.h) - 1 else 0.0)

    def frame(self, f):
        a = self.at(f)
        i = int(a)
        e, j = a - i, min(len(self.h) - 1, i + 1)
        h, s = self.h[i] + (self.h[j] - self.h[i]) * e, self.side
        out = float(ease((f / FPS - self.leg * len(self.h) + .6) / 4.4))
        ac, B, bx = [(c / 255) ** 2.2 for c in self.look["accent"]], [], []
        for n, k in enumerate(self.keys):
            if abs(n - a) < 7:
                x, q = s * n * self.STEP, self.h[n]
                lit = max(0.0, 1 - abs(n - a) * 1.4)
                bx.append(R.box((x - .62, -.62, 0), (x + .62, .62, q), [.05 + .09 * c for c in ac], [c * (.35 + 1.0 * lit) for c in ac], .30))
                r = .98 if k != "saturn" else .74
                B.append(body(k, (x, 0, q + 1.0), r, 200 + 30 * n + f * .5, 14 if k == "saturn" else None, lean=6 if k == "saturn" else 0))
        x, d = s * a * self.STEP, 8.3 + 3.0 * out
        return dict(balls=B, boxes=bx, cam=dict(pos=(x - s * .9 + .2 * math.sin(f * .008), -d, h * .72 + 1.9), look=(x + s * .75 * (1 - out), 0, h * .80 + 1.15), fov=40 if not self.tall else 56), env=self.env(f, light=(-.55 * s, -.75, .5)))

    def labels(self, f):
        a, (_, _, unit, dig, _), out = self.at(f), D.METRIC[self.m], []
        for n, k in enumerate(self.keys):
            b = float(np.clip((a - n + .5) * 4, 0, 1)) * float(np.clip((1.9 - a + n) * 2, 0, 1))
            if b > 0:
                v = self.v[n]
                t = f"{int(v)} moon" + ("" if int(v) == 1 else "s") if self.m == "moons" else D.show(v, dig, unit)
                out.append(dict(p=(self.side * n * self.STEP, 0, self.h[n] + 2.12), size=.36, strong=.85, name=D.A[k]["name"], sub=t, tag="", a=b))
        return out


KINDS = dict(trip=Trip, size=Size, drop=Drop, spin=Spin, race=Race, tower=Tower, light=Light, sky=Sky)


def make(kind, keys, look, title, rng, metric=None, leg=None):
    """leg = seconds for one world (0 = as the scene likes it)"""
    if kind in ("close", "deep", "stand"):
        from cosmos import worlds as W
        return dict(close=W.Close, deep=W.Dive, stand=W.Tour)[kind](keys, look, title, rng, **({"leg": leg} if leg else {}))
    o = {} if not leg else dict(hold=leg * .36, go=leg * .64) if kind in ("size", "walk") else dict(leg=leg)
    s = Size(keys, look, title, rng, metric=metric, **o) if kind == "walk" else Tower(keys, metric, look, title, rng) if kind == "tower" else KINDS[kind](keys, look, title, rng, **(o if kind in ("size", "trip", "sky", "light") else {}))
    return s
