"""Objects (donuts, frogs, planets ...) and worlds (ocean, lava, city ...) for the invented simulations. All drawn by code."""
import colorsys
import math

import cv2
import numpy as np

import cast
import props
from draw import hsv
from props import _disc, _done, _fill, _new, mix

W, K = (255, 255, 255), (22, 20, 28)
# name: (singular, plural, own colour or None = takes the colours of the palette)
OBJECTS = {
    "ball": ("ball", "balls", None), "donut": ("donut", "donuts", None), "star": ("star", "stars", None),
    "heart": ("heart", "hearts", None), "coin": ("coin", "coins", (255, 196, 30)), "egg": ("egg", "eggs", (250, 232, 205)),
    "orange": ("orange", "oranges", (255, 150, 25)), "melon": ("melon", "melons", (70, 190, 80)),
    "cookie": ("cookie", "cookies", (214, 150, 84)), "smiley": ("smiley", "smileys", (255, 214, 40)),
    "eye": ("eye", "eyes", None), "flower": ("flower", "flowers", None), "bubble": ("bubble", "bubbles", None),
    "gem": ("gem", "gems", None), "popcorn": ("popcorn", "popcorns", (255, 240, 200)), "balloon": ("balloon", "balloons", None),
    "button": ("button", "buttons", None), "football": ("football", "footballs", (245, 245, 250)),
    "snowflake": ("snowflake", "snowflakes", (190, 235, 255)), "frog": ("frog", "frogs", (80, 210, 70)),
    "chick": ("chick", "chicks", (255, 222, 60)), "ghost": ("ghost", "ghosts", (240, 244, 255)),
    "mushroom": ("mushroom", "mushrooms", (235, 50, 50)), "pumpkin": ("pumpkin", "pumpkins", (255, 130, 20)),
    "planet": ("planet", "planets", None), "candy": ("candy", "candies", None), "cat": ("cat", "cats", (255, 165, 70)),
    "bee": ("bee", "bees", (255, 205, 30)), "dice": ("dice", "dice", None), "pizza": ("pizza", "pizzas", (255, 200, 80)),
    "tennis": ("tennis ball", "tennis balls", (205, 240, 50)), "virus": ("virus", "viruses", None),
}

for _k in ("fish", "mouse", "cheese", "penguin", "duck", "crab", "dragon", "anvil", "elephant", "car", "rocket", "moon", "sun", "earth", "snowman", "house",
           "icecream", "cake", "robot", "tree", "gift", "burger", "apple", "strawberry", "doll"):
    OBJECTS[_k] = cast.CAST[_k][:3]                              # the actors of the stories can be multiplied too


def _star(c, R, r, k, a0=-math.pi / 2):
    a = a0 + np.arange(2 * k) * math.pi / k
    q = np.where(np.arange(2 * k) % 2 == 0, R, r)
    return np.stack([c + q * np.cos(a), c + q * np.sin(a)], 1)


def _oval(x, y, rx, ry, n=40):
    a = np.linspace(0, 2 * math.pi, n)
    return np.stack([x + rx * np.cos(a), y + ry * np.sin(a)], 1)


def _ball(im, col, r=96, rim=0.35):
    _disc(im, (100, 100), r, mix(col, K, rim))
    _disc(im, (100, 100), r - 7, col)


def _eyes(im, y=84, dx=32, r=15, look=3):
    for s in (-1, 1):
        _disc(im, (100 + s * dx, y), r, W)
        _disc(im, (100 + s * dx + look, y + 2), r * 0.55, K)


def _smile(im, y, w, h, col=K, t=7):
    a = np.linspace(0.15, math.pi - 0.15, 14)
    p = np.stack([100 + w * np.cos(a), y + h * np.sin(a)], 1)
    cv2.polylines(im, [np.round(p * 16).astype(np.int32)], False, (*map(float, col), 255.0), t, cv2.LINE_AA, 4)


def obj(size, name, col):
    if name in cast.CAST:
        return cast.paint(size, name)
    n, c = 200, 100
    if name in ("balloon", "popcorn", "gem"):
        return {"balloon": lambda: props.balloon(size, col), "popcorn": lambda: props.popcorn(size, int(sum(col)) % 7),
                "gem": lambda: props.gem(size, col, 5 + int(sum(col)) % 4)}[name]()
    im = _new(n)
    dark, light = mix(col, K, 0.35), mix(col, W, 0.45)
    if name == "donut":
        _disc(im, (c, c), 96, (196, 128, 62))
        a = np.linspace(0, 2 * math.pi, 90)
        q = 84 + 5 * np.sin(a * 9)
        _fill(im, np.stack([c + q * np.cos(a), c + q * np.sin(a)], 1), col)
        r = np.random.default_rng(3)
        for k in range(22):
            a, d = k * 2.4, r.uniform(48, 74)
            p = np.array([c + d * math.cos(a), c + d * math.sin(a)])
            u = r.uniform(-1, 1, 2)
            u = u / np.linalg.norm(u) * 7
            cv2.line(im, tuple(map(int, p - u)), tuple(map(int, p + u)), (*[(255., 255., 255.), (255., 230., 60.), (60., 220., 255.), (255., 70., 120.)][k % 4], 255.), 6, cv2.LINE_AA)
        _disc(im, (c, c), 34, (150, 92, 40))
        _disc(im, (c, c), 27, (16, 16, 24))
    elif name == "star":
        _fill(im, _star(c, 99, 50, 5), dark)
        _fill(im, _star(c, 88, 45, 5), col)
        _eyes(im, 96, 18, 11, 0)
        _smile(im, 108, 16, 14, t=5)
    elif name == "heart":
        t = np.linspace(0, 2 * math.pi, 80)
        x, y = 16 * np.sin(t) ** 3, -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
        _fill(im, np.stack([c + x * 6.0, c - 6 + y * 6.0], 1), dark)
        _fill(im, np.stack([c + x * 5.4, c - 7 + y * 5.4], 1), col)
        _fill(im, _oval(62, 62, 17, 12), light)
    elif name == "coin":
        _ball(im, col)
        _disc(im, (c, c), 70, dark, 6)
        _fill(im, _star(c, 50, 22, 5), light)
    elif name == "egg":
        _fill(im, _oval(c, c + 4, 78, 94), dark)
        _fill(im, _oval(c, c + 2, 72, 88), col)
        _fill(im, _oval(76, 62, 17, 24), W)
    elif name == "orange":
        _ball(im, col)
        _disc(im, (c, c), 78, (255, 238, 200))
        for k in range(8):
            a = k * math.pi / 4
            s = [(c + 12 * math.cos(a + .39), c + 12 * math.sin(a + .39))] + [(c + 72 * math.cos(a + f), c + 72 * math.sin(a + f)) for f in (0.08, 0.28, 0.5, 0.7)]
            _fill(im, s, mix(col, W, 0.12))
    elif name == "melon":
        _ball(im, (40, 140, 60))
        _disc(im, (c, c), 82, (215, 250, 200))
        _disc(im, (c, c), 74, (255, 72, 90))
        for k in range(9):
            a, d = k * 2.4, 22 + 5.2 * k
            _fill(im, _oval(c + d * math.cos(a), c + d * math.sin(a), 5, 8, 10), K)
    elif name == "cookie":
        _ball(im, col)
        r = np.random.default_rng(5)
        for k in range(9):
            a, d = k * 2.4, 12 + 7.2 * k
            _disc(im, (c + d * math.cos(a), c + d * math.sin(a)), r.uniform(9, 14), (84, 46, 24))
    elif name == "smiley":
        _ball(im, col)
        for s in (-1, 1):
            _fill(im, _oval(c + s * 32, 78, 11, 17), K)
        _smile(im, 104, 50, 42, t=11)
    elif name == "eye":
        _disc(im, (c, c), 96, (196, 200, 214))
        _disc(im, (c, c), 90, W)
        _disc(im, (c + 8, c + 4), 52, dark)
        _disc(im, (c + 8, c + 4), 46, col)
        _disc(im, (c + 8, c + 4), 24, K)
        _disc(im, (c - 8, c - 14), 12, W)
    elif name == "flower":
        for k in range(6):
            a = k * math.pi / 3
            _disc(im, (c + 55 * math.cos(a), c + 55 * math.sin(a)), 42, dark)
        for k in range(6):
            a = k * math.pi / 3
            _disc(im, (c + 55 * math.cos(a), c + 55 * math.sin(a)), 37, col)
        _disc(im, (c, c), 34, (255, 214, 60) if sum(abs(a - b) for a, b in zip(col, (255, 214, 60))) > 120 else (150, 80, 30))
    elif name == "bubble":
        _disc(im, (c, c), 96, light)
        _disc(im, (c, c), 88, mix(col, (10, 16, 34), 0.62))
        _disc(im, (c + 8, c + 10), 70, mix(col, (10, 16, 34), 0.74))
        _fill(im, _oval(66, 60, 22, 14), W)
        _disc(im, (138, 140), 8, light)
    elif name == "button":
        _ball(im, col)
        _disc(im, (c, c), 68, dark, 7)
        for x, y in ((80, 80), (120, 80), (80, 120), (120, 120)):
            _disc(im, (x, y), 11, K)
    elif name == "football":
        _ball(im, col)
        _fill(im, _star(c, 34, 27.5, 5), K)
        for k in range(5):
            a = -math.pi / 2 + k * 2 * math.pi / 5
            p = (c + 88 * math.cos(a), c + 88 * math.sin(a))
            cv2.line(im, (int(c + 32 * math.cos(a)), int(c + 32 * math.sin(a))), (int(p[0]), int(p[1])), (*map(float, K), 255.), 6, cv2.LINE_AA)
            _fill(im, [(c + 94 * math.cos(a + f), c + 94 * math.sin(a + f)) for f in (-.28, 0, .28)] + [(c + 68 * math.cos(a), c + 68 * math.sin(a))], K)
    elif name == "snowflake":
        _disc(im, (c, c), 96, (70, 130, 200))
        _disc(im, (c, c), 90, (28, 70, 140))
        for k in range(6):
            a = k * math.pi / 3
            u = np.array([math.cos(a), math.sin(a)])
            w = np.array([-u[1], u[0]])
            e = c + u * 78
            L = lambda p, q: cv2.line(im, tuple(map(int, p)), tuple(map(int, q)), (*map(float, col), 255.), 9, cv2.LINE_AA)   # noqa: E731
            L((c, c), e)
            for s in (-1, 1):
                L(c + u * 46, c + u * 66 + s * w * 20)
    elif name == "frog":
        for s in (-1, 1):
            _disc(im, (c + s * 48, 40), 34, dark)
            _disc(im, (c + s * 48, 40), 29, col)
        _fill(im, _oval(c, 112, 96, 82), dark)
        _fill(im, _oval(c, 110, 90, 76), col)
        _eyes(im, 40, 48, 20)
        _smile(im, 112, 56, 34, t=8)
        for s in (-1, 1):
            _disc(im, (c + s * 66, 124), 11, (255, 130, 140))
    elif name == "chick":
        _ball(im, col)
        _eyes(im, 82, 36, 13, 0)
        _fill(im, [(80, 98), (120, 98), (100, 126)], (255, 130, 30))
        for s in (-1, 1):
            _disc(im, (c + s * 58, 112), 12, (255, 170, 110))
    elif name == "ghost":
        a = np.linspace(math.pi, 2 * math.pi, 30)
        top = np.stack([c + 84 * np.cos(a), 88 + 84 * np.sin(a)], 1)
        x = np.linspace(184, 16, 40)
        _fill(im, np.vstack([top, np.stack([x, 176 + 14 * np.sin((x - 16) / 168 * 7 * math.pi)], 1)]), col)
        for s in (-1, 1):
            _fill(im, _oval(c + s * 30, 82, 13, 19), K)
        _fill(im, _oval(c, 124, 15, 19), K)
    elif name == "mushroom":
        _fill(im, _oval(c, 140, 46, 52), (250, 232, 205))
        a = np.linspace(math.pi, 2 * math.pi, 30)
        _fill(im, np.vstack([np.stack([c + 96 * np.cos(a), 108 + 100 * np.sin(a)], 1), _oval(c, 108, 96, 22)[:20]]), col)
        for x, y, q in ((100, 44, 20), (46, 80, 15), (154, 80, 15), (100, 96, 10)):
            _disc(im, (x, y), q, W)
        _eyes(im, 148, 18, 9, 0)
    elif name == "pumpkin":
        for dx, rx in ((-44, 48), (44, 48), (0, 46)):
            _fill(im, _oval(c + dx, 108, rx, 84), dark)
            _fill(im, _oval(c + dx, 108, rx - 6, 78), col)
        _fill(im, [(90, 30), (114, 10), (122, 18), (110, 36)], (70, 150, 60))
        for s in (-1, 1):
            _fill(im, [(c + s * 34 - 16, 100), (c + s * 34 + 16, 100), (c + s * 34, 72)], K)
        _fill(im, [(50, 122), (150, 122), (128, 154), (114, 138), (100, 156), (86, 138), (72, 154)], K)
    elif name == "planet":
        _ball(im, col, 78)
        for y, h in ((74, 11), (104, 8), (128, 10)):
            w = math.sqrt(max(0, 70 ** 2 - (y - c) ** 2))
            _fill(im, _oval(c, y, w, h), mix(col, W, 0.3) if y != 104 else dark)
        a = np.linspace(-0.1, math.pi + 0.1, 40)
        p = np.stack([c + 97 * np.cos(a), c + 6 + 30 * np.sin(a)], 1)
        cv2.polylines(im, [np.round(p * 16).astype(np.int32)], False, (255., 232., 180., 255.), 11, cv2.LINE_AA, 4)
    elif name == "candy":
        for k in range(12):
            a = k * math.pi / 6
            b = np.linspace(0, 1, 12)
            p0 = np.stack([c + 94 * b * np.cos(a + b * 1.5), c + 94 * b * np.sin(a + b * 1.5)], 1)
            p1 = np.stack([c + 94 * b * np.cos(a + .56 + b * 1.5), c + 94 * b * np.sin(a + .56 + b * 1.5)], 1)
            _fill(im, np.vstack([p0, p1[::-1]]), col if k % 2 else W)
        _disc(im, (c, c), 94, dark, 6)
    elif name == "cat":
        for s in (-1, 1):
            _fill(im, [(c + s * 88, 8), (c + s * 92, 92), (c + s * 20, 42)], dark)
            _fill(im, [(c + s * 80, 26), (c + s * 80, 76), (c + s * 38, 46)], (255, 170, 180))
        _fill(im, _oval(c, 112, 92, 80), dark)
        _fill(im, _oval(c, 111, 86, 74), col)
        for s in (-1, 1):
            _fill(im, _oval(c + s * 36, 98, 12, 18), K)
            _disc(im, (c + s * 36 + 3, 92), 5, W)
        _fill(im, [(90, 120), (110, 120), (100, 132)], (255, 110, 130))
        _smile(im, 132, 22, 16, t=5)
    elif name == "bee":
        for s in (-1, 1):
            _fill(im, _oval(c + s * 44, 42, 36, 34), (205, 235, 255))
        _fill(im, _oval(c, 112, 92, 78), K)
        _fill(im, _oval(c, 112, 86, 72), col)
        for x in (96, 136):
            h = math.sqrt(max(0, 1 - ((x + 10 - c) / 86) ** 2)) * 70
            _fill(im, [(x, 112 - h), (x + 20, 112 - h), (x + 20, 112 + h), (x, 112 + h)], K)
        _disc(im, (58, 96), 13, W)
        _disc(im, (56, 98), 8, K)
    elif name == "dice":
        p = np.vstack([_oval(c + sx * 58, c + sy * 58, 26, 26)[k * 10:k * 10 + 10] for k, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1)))])
        _fill(im, p, dark)
        _fill(im, c + (p - c) * 0.92, col)
        for x, y in ((64, 64), (136, 64), (100, 100), (64, 136), (136, 136)):
            _disc(im, (x, y), 13, W)
    elif name == "pizza":
        _ball(im, (206, 140, 70))
        _disc(im, (c, c), 78, col)
        for k in range(8):
            a, d = k * 2.4, 14 + 6.6 * k
            _disc(im, (c + d * math.cos(a), c + d * math.sin(a)), 14, (215, 50, 40))
    elif name == "tennis":
        _ball(im, col)
        for s in (-1, 1):
            a = np.linspace(-0.85, 0.85, 20)
            p = np.stack([c + s * 118 - s * 82 * np.cos(a), c + 96 * np.sin(a)], 1)
            cv2.polylines(im, [np.round(p * 16).astype(np.int32)], False, (250., 250., 250., 255.), 9, cv2.LINE_AA, 4)
        im *= (np.hypot(*(np.mgrid[0:n, 0:n] - 100.0)) < 96)[..., None]
    elif name == "virus":
        for k in range(10):
            a = k * math.pi / 5
            cv2.line(im, (c, c), (int(c + 84 * math.cos(a)), int(c + 84 * math.sin(a))), (*map(float, dark), 255.), 9, cv2.LINE_AA)
            _disc(im, (c + 86 * math.cos(a), c + 86 * math.sin(a)), 12, light)
        _disc(im, (c, c), 68, dark)
        _disc(im, (c, c), 62, col)
        _eyes(im, 90, 24, 15, 0)
        _smile(im, 112, 24, 16, t=6)
    else:
        _ball(im, col, rim=.6)
        _fill(im, _oval(62, 52, 20, 13), mix(col, W, 0.7))
        for s in (-1, 1):                                        # two eyes: every ball is somebody
            _fill(im, _oval(100 + s * 26, 96, 13, 18), K)
            _disc(im, (100 + s * 26 - 4, 89), 5, W)
    return _done(im, size)


UPRIGHT = {"ball", *cast.CAST, "egg", "smiley", "star", "frog", "chick", "ghost", "mushroom", "pumpkin", "cat", "bee", "balloon", "virus", "heart", "planet", "eye"}
_R = {}


def sprite(name, size, col, angle):
    """cached, also the rotated versions (24 directions; faces only lean a little)."""
    size = max(6, int(size))
    if size > 48:
        size = int(round(size / 4) * 4)
    if name in UPRIGHT:
        angle = 0.35 * math.sin(angle)
    q = int(round(angle / (2 * math.pi) * 24)) % 24
    key = (name, size, col, q)
    if key not in _R:
        if len(_R) > 4000:
            _R.clear()
        base = (name, size, col, -1)
        if base not in _R:
            _R[base] = obj(size, name, col)
        _R[key] = props.spin(_R[base], q * 2 * math.pi / 24)
    return _R[key]


# ---------------------------------------------------------------- worlds: painted once per canvas, behind everything
WORLDS = {"space": (200, 150, 255), "ocean": (90, 220, 255), "lava": (255, 120, 40), "ice": (170, 230, 255),
          "candy": (255, 130, 200), "jungle": (120, 230, 90), "city": (255, 220, 110), "desert": (255, 180, 90),
          "retro": (255, 60, 200), "chalk": (235, 240, 235), "matrix": (60, 255, 120), "aurora": (100, 255, 200),
          "clouds": (255, 255, 255), "autumn": (255, 150, 60)}


def world(name, w, h, seed):
    """rgb picture w x h (dark enough for bright objects and white text)"""
    r = np.random.default_rng(seed)
    s = h / 540.0
    H, Wd = 540, int(round(w / s))
    G = {"space": ((10, 6, 30), (34, 10, 56)), "ocean": ((6, 62, 104), (2, 14, 40)), "lava": ((22, 6, 8), (96, 24, 6)),
         "ice": ((24, 54, 92), (70, 112, 150)), "candy": ((96, 28, 82), (58, 18, 88)), "jungle": ((8, 44, 26), (4, 20, 12)),
         "city": ((14, 14, 46), (70, 34, 84)), "desert": ((74, 30, 64), (168, 84, 40)), "retro": ((16, 4, 40), (92, 14, 92)),
         "chalk": ((22, 52, 42), (16, 40, 32)), "matrix": ((0, 10, 4), (0, 20, 8)), "aurora": ((4, 12, 34), (10, 34, 50)),
         "clouds": ((36, 88, 150), (96, 150, 190)), "autumn": ((62, 26, 18), (104, 52, 20))}[name]
    t = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
    im = np.repeat(np.array(G[0], np.float32) * (1 - t) + np.array(G[1], np.float32) * t, Wd, 1).copy()
    ov = np.zeros((H, Wd, 3), np.uint8)                          # letters are drawn here (OpenCV wants 8 bit for text)
    P = lambda p: [np.round(np.asarray(p) * 16).astype(np.int32)]                               # noqa: E731
    poly = lambda p, c: cv2.fillPoly(im, P(p), tuple(map(float, c)), cv2.LINE_AA, 4)             # noqa: E731
    disc = lambda x, y, q, c, th=-1: cv2.circle(im, (int(x), int(y)), max(1, int(q)), tuple(map(float, c)), th, cv2.LINE_AA)   # noqa: E731

    def haze(cols, n, q, k):
        g = np.zeros((H // 6, Wd // 6, 3), np.float32)
        for _ in range(n):
            cv2.circle(g, (int(r.uniform(0, Wd / 6)), int(r.uniform(0, H / 6))), int(r.uniform(.5, 1) * q / 6), tuple(map(float, cols[int(r.integers(len(cols)))])), -1)
        im[:] += cv2.resize(cv2.GaussianBlur(g, (0, 0), q / 9), (Wd, H)) * k
    if name == "space":
        haze([(120, 40, 200), (40, 80, 220), (220, 40, 120)], 7, 130, 0.4)
        for _ in range(230):
            v = r.uniform(90, 255)
            disc(r.uniform(0, Wd), r.uniform(0, H), r.choice([1, 1, 1, 2]), (v, v, 255))
    elif name == "ocean":
        for _ in range(7):
            x, d = r.uniform(0, Wd), r.uniform(20, 60)
            o = im.copy()
            poly([(x, 0), (x + d, 0), (x + d * 3 - 120, H), (x - 120, H)], (60, 150, 190))
            im[:] = o * 0.86 + im * 0.14
        for _ in range(34):
            x, y, q = r.uniform(0, Wd), r.uniform(0, H), r.uniform(3, 12)
            disc(x, y, q, (70, 160, 200), 2)
        for _ in range(22):
            x, hh, p = r.uniform(0, Wd), r.uniform(50, 150), r.uniform(0, 6)
            y = np.linspace(0, 1, 16)
            cx = x + 14 * np.sin(y * 7 + p)
            wd = 7 * (1 - y) + 1
            poly(np.vstack([np.stack([cx - wd, H - y * hh], 1), np.stack([cx + wd, H - y * hh], 1)[::-1]]), (8, 84 + r.uniform(0, 40), 62))
    elif name == "lava":
        haze([(255, 80, 0)], 6, 120, 0.3)
        for _ in range(16):
            p = np.array([r.uniform(0, Wd), r.uniform(H * .3, H)])
            q = [p.copy()]
            for _ in range(7):
                p = p + r.uniform(-45, 45, 2)
                q.append(p.copy())
            for c, th in (((150, 30, 0), 7), ((255, 130, 20), 2)):
                cv2.polylines(im, P(q), False, tuple(map(float, c)), th, cv2.LINE_AA, 4)
    elif name == "ice":
        for _ in range(14):
            x, y = r.uniform(0, Wd), r.choice([0, H])
            d, L = r.uniform(18, 50), r.uniform(50, 170) * (1 if y == 0 else -1)
            poly([(x - d, y), (x + d, y), (x + r.uniform(-9, 9), y + L)], (112, 170, 205))
        for _ in range(90):
            disc(r.uniform(0, Wd), r.uniform(0, H), r.choice([1, 2, 3]), (200, 226, 242))
    elif name == "candy":
        for k in range(-12, 40):
            poly([(k * 70, 0), (k * 70 + 32, 0), (k * 70 - 200 + 32, H), (k * 70 - 200, H)], (124, 44, 108))
        for _ in range(26):
            disc(r.uniform(0, Wd), r.uniform(0, H), r.uniform(4, 11), hsv(r.random(), 0.55, 0.75))
    elif name in ("jungle", "autumn"):
        for _ in range(70):
            x, y, a, L = r.uniform(0, Wd), r.uniform(0, H), r.uniform(0, 6.28), r.uniform(16, 46)
            f = r.uniform(0.5, 1.1)
            col = (14 * f, 92 * f, 40 * f) if name == "jungle" else [(170 * f, 70 * f, 20 * f), (190 * f, 110 * f, 24 * f), (140 * f, 34 * f, 22 * f)][int(r.integers(3))]
            u, v = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
            b = np.linspace(0, 1, 9)[:, None]
            w0 = np.sin(b * math.pi) * L * 0.3
            poly([x, y] + np.vstack([u * b * L + v * w0, (u * b * L - v * w0)[::-1]]), col)
    elif name == "city":
        disc(Wd * .84, 74, 34, (250, 236, 190))
        x = 0
        while x < Wd:
            b, hh = r.uniform(34, 76), r.uniform(120, 370)
            cv2.rectangle(im, (int(x), int(H - hh)), (int(x + b), H), (13., 12., 32.), -1)
            for yy in np.arange(H - hh + 12, H - 8, 17):
                for xx in np.arange(x + 7, x + b - 9, 13):
                    if r.random() < 0.36:
                        cv2.rectangle(im, (int(xx), int(yy)), (int(xx + 6), int(yy + 8)), (190., 150., 66.), -1)
            x += b + 3
    elif name == "desert":
        disc(Wd * .16, 120, 46, (255, 200, 110))
        x = np.linspace(0, Wd, 60)
        for k in range(4):
            y = 300 + k * 60 - 34 * np.sin(x * r.uniform(.005, .01) + r.uniform(0, 6))
            poly(np.vstack([np.stack([x, y], 1), [(Wd, H), (0, H)]]), (126 - k * 24, 62 - k * 11, 36 - k * 5))
    elif name == "retro":
        disc(Wd / 2, 270, 170, (190, 50, 110))
        for k in range(8):
            cv2.rectangle(im, (0, 250 + k * 22), (Wd, 253 + k * 24), (40., 8., 60.), -1)
        cv2.rectangle(im, (0, 380), (Wd, H), (14., 4., 34.), -1)
        for k in range(-16, 17):
            cv2.line(im, (int(Wd / 2 + k * 34), 380), (int(Wd / 2 + k * 150), H), (190., 30., 170.), 1, cv2.LINE_AA)
        for k in range(8):
            y = 380 + 160 * (k / 7.5) ** 2
            cv2.line(im, (0, int(y)), (Wd, int(y)), (190., 30., 170.), 1, cv2.LINE_AA)
    elif name == "chalk":
        haze([(60, 80, 70)], 8, 100, 0.25)
        for _ in range(30):
            x, y, q = r.uniform(0, Wd), r.uniform(0, H), r.uniform(8, 24)
            k = int(r.integers(4))
            c = (96., 128., 112.)
            if k == 0:
                disc(x, y, q, c, 2)
            elif k == 3:
                cv2.putText(ov, str(r.choice(["x2", "+1", "2n", "=?", "%", "pi"])), (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, c, 2, cv2.LINE_AA)
            else:
                a = np.arange(k + 3) * 2 * math.pi / (k + 2) + r.uniform(0, 6)
                cv2.polylines(im, P(np.stack([x + q * np.cos(a), y + q * np.sin(a)], 1)), True, c, 2, cv2.LINE_AA, 4)
    elif name == "matrix":
        for x in range(4, Wd, 15):
            y, n = r.uniform(-200, H), int(r.integers(6, 24))
            for k in range(n):
                cv2.putText(ov, chr(int(r.integers(48, 58))), (x, int(y + k * 17)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (10., 30. + 130. * k / n, 30.), 1, cv2.LINE_AA)
    elif name == "aurora":
        for k in range(5):
            x = np.linspace(0, Wd, 50)
            y = 150 + k * 34 + 50 * np.sin(x * r.uniform(.004, .009) + r.uniform(0, 6))
            g = np.zeros_like(im)
            cv2.fillPoly(g, P(np.vstack([np.stack([x, y - 70], 1), np.stack([x, y], 1)[::-1]])), tuple(map(float, hsv(r.uniform(.36, .8), .8, .55))), cv2.LINE_AA, 4)
            im[:] += cv2.GaussianBlur(g, (0, 0), 17) * .42
        for _ in range(100):
            disc(r.uniform(0, Wd), r.uniform(0, H * .7), 1, (170, 190, 210))
        poly([(0, H), (0, 470)] + [(x, 470 - r.uniform(0, 55) * (k % 2)) for k, x in enumerate(np.linspace(0, Wd, 30))] + [(Wd, H)], (4, 12, 20))
    elif name == "clouds":
        for _ in range(13):
            x, y, q = r.uniform(0, Wd), r.uniform(20, H), r.uniform(18, 42)
            for dx, dy, f in ((-1.2, .2, .7), (1.2, .2, .7), (0, -.15, 1), (.6, -.1, .8), (-.6, -.05, .8)):
                disc(x + dx * q, y + dy * q, q * f, (150, 184, 212))
    im = np.clip(np.maximum(im, ov), 0, 255).astype(np.uint8)
    return cv2.resize(im, (w, h), interpolation=cv2.INTER_CUBIC)


def accent(name):
    return WORLDS[name]


def rainbow(k, n):
    return tuple(int(255 * v) for v in colorsys.hsv_to_rgb(k / n, 0.8, 1))
