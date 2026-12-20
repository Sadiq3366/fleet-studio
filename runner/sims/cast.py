"""The actors and props of the story simulations (fish, shark, mouse, snowman, castle, anvil ...). All drawn by code on a 200 x 200 board."""
import math

import cv2
import numpy as np

from props import _disc, _done, _fill, _new, mix

W, K = (255, 255, 255), (22, 20, 28)
# name: (singular, plural, colour, what it is made of)
CAST = {
    "fish": ("goldfish", "goldfish", (255, 140, 30), "bubble"), "shark": ("shark", "sharks", (110, 140, 170), "soft"),
    "mouse": ("mouse", "mice", (175, 175, 190), "soft"), "cheese": ("cheese", "cheeses", (255, 205, 50), "soft"),
    "penguin": ("penguin", "penguins", (40, 46, 66), "soft"), "duck": ("duck", "ducks", (255, 220, 50), "rubber"),
    "crab": ("crab", "crabs", (240, 70, 50), "wood"), "dragon": ("dragon", "dragons", (70, 190, 90), "soft"),
    "anvil": ("anvil", "anvils", (96, 102, 118), "metal"), "elephant": ("elephant", "elephants", (150, 160, 185), "soft"),
    "car": ("car", "cars", (230, 50, 60), "metal"), "rocket": ("rocket", "rockets", (235, 238, 245), "metal"),
    "moon": ("moon", "moons", (225, 222, 205), "stone"), "sun": ("sun", "suns", (255, 200, 40), "bubble"),
    "earth": ("earth", "earths", (50, 130, 240), "stone"), "galaxy": ("galaxy", "galaxies", (190, 120, 255), "glass"),
    "snowman": ("snowman", "snowmen", (244, 248, 255), "soft"), "castle": ("sandcastle", "sandcastles", (232, 190, 110), "stone"),
    "house": ("house", "houses", (222, 110, 80), "wood"), "icecream": ("ice cream", "ice creams", (255, 170, 200), "soft"),
    "cake": ("cake", "cakes", (255, 190, 210), "soft"), "robot": ("robot", "robots", (130, 190, 215), "metal"),
    "pyramid": ("pyramid", "pyramids", (235, 195, 100), "stone"), "tree": ("Christmas tree", "Christmas trees", (40, 160, 80), "wood"),
    "trap": ("mousetrap", "mousetraps", (205, 155, 95), "wood"), "crate": ("crate", "crates", (200, 140, 75), "wood"),
    "gift": ("gift", "gifts", (230, 50, 90), "wood"), "ice": ("ice block", "ice blocks", (150, 220, 255), "glass"),
    "brick": ("brick", "bricks", (205, 85, 60), "stone"), "tnt": ("TNT box", "TNT boxes", (225, 45, 40), "wood"),
    "burger": ("burger", "burgers", (225, 150, 70), "soft"), "apple": ("apple", "apples", (230, 45, 50), "wood"),
    "strawberry": ("strawberry", "strawberries", (240, 40, 70), "soft"), "doll": ("doll", "dolls", (225, 50, 60), "wood"),
}


def _oval(x, y, rx, ry, n=40, a0=0.0, a1=2 * math.pi):
    a = np.linspace(a0, a1, n)
    return np.stack([x + rx * np.cos(a), y + ry * np.sin(a)], 1)


def _line(im, pts, col, t, closed=False):
    cv2.polylines(im, [np.round(np.asarray(pts, float) * 16).astype(np.int32)], closed, (*map(float, col), 255.0), t, cv2.LINE_AA, 4)


def _eye(im, x, y, r, look=0.25):
    _disc(im, (x, y), r, W)
    _disc(im, (x + r * look, y + r * 0.1), r * 0.55, K)
    _disc(im, (x + r * look - r * .2, y - r * .2), r * 0.18, W)


def _rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _body(im, pts, col, edge=0.93):
    """filled shape with a darker rim"""
    p = np.asarray(pts, float)
    c = p.mean(0)
    _fill(im, p, mix(col, K, 0.42))
    _fill(im, c + (p - c) * edge, col)


def paint(size, name, col=None):
    im = _new(200)
    col = col or CAST[name][2]
    dark, light = mix(col, K, 0.35), mix(col, W, 0.4)
    if name == "fish":
        _fill(im, [(58, 100), (6, 48), (20, 100), (6, 152)], dark)
        _fill(im, [(80, 60), (120, 18), (136, 62)], dark)
        _body(im, _oval(114, 100, 80, 52), col)
        for x in (82, 106):
            _line(im, _oval(x - 30, 100, 34, 40, 14, -0.9, 0.9), light, 5)
        _eye(im, 158, 86, 15)
        _line(im, _oval(176, 112, 14, 9, 10, 0.5, 2.6), K, 5)
    elif name == "shark":
        _fill(im, [(40, 100), (2, 36), (26, 100), (6, 150)], dark)
        _fill(im, [(80, 66), (100, 14), (132, 66)], dark)
        _fill(im, [(96, 130), (84, 176), (126, 134)], dark)
        _body(im, _oval(112, 100, 86, 44), col)
        _fill(im, _oval(120, 118, 74, 25), (232, 238, 244))
        _fill(im, [(128, 112), (190, 100), (182, 124), (148, 136)], (120, 20, 30))
        for k in range(5):
            _fill(im, [(134 + k * 11, 112 - k * 2), (143 + k * 11, 110 - k * 2), (139 + k * 11, 122 - k * 2)], W)
        _eye(im, 150, 82, 10)
        _line(im, [(136, 66), (162, 74)], K, 6)
    elif name == "mouse":
        _line(im, [(30, 140), (8, 120), (14, 92), (2, 74)], (240, 150, 160), 7)
        _disc(im, (84, 54), 34, dark)
        _disc(im, (84, 54), 22, (255, 170, 180))
        _body(im, _oval(98, 118, 84, 60), col)
        _disc(im, (122, 52), 32, dark)
        _disc(im, (122, 52), 21, (255, 170, 180))
        _eye(im, 146, 100, 13)
        _disc(im, (184, 118), 10, (255, 110, 130))
        for d in (-10, 4, 18):
            _line(im, [(160, 124), (192, 130 + d)], K, 2)
    elif name == "cheese":
        _fill(im, [(10, 120), (190, 40), (190, 170), (10, 170)], dark)
        _fill(im, [(18, 126), (182, 52), (182, 162), (18, 162)], col)
        for x, y, r in ((62, 136, 14), (112, 112, 18), (150, 144, 13), (158, 88, 12), (98, 152, 7)):
            _disc(im, (x, y), r, mix(col, (170, 100, 0), 0.5))
    elif name == "penguin":
        _body(im, _oval(100, 104, 74, 92), col)
        _fill(im, _oval(100, 124, 50, 66), W)
        for s in (-1, 1):
            _fill(im, _oval(100 + s * 34, 190, 24, 9), (255, 160, 40))
            _eye(im, 100 + s * 24, 66, 14, 0)
        _fill(im, [(84, 84), (116, 84), (100, 106)], (255, 160, 40))
    elif name == "duck":
        _body(im, _oval(88, 134, 82, 52), col)
        _body(im, _oval(134, 64, 48, 48), col)
        _fill(im, [(170, 58), (200, 70), (170, 84)], (255, 120, 30))
        _fill(im, _oval(74, 130, 40, 24), dark)
        _eye(im, 146, 54, 11)
    elif name == "crab":
        for s in (-1, 1):
            for k in range(3):
                _line(im, [(100 + s * 50, 120 + k * 12), (100 + s * 88, 134 + k * 18)], dark, 9)
            _line(im, [(100 + s * 60, 96), (100 + s * 80, 60)], dark, 12)
            _disc(im, (100 + s * 78, 46), 24, col)
            cv2.fillPoly(im, [np.array([(100 + s * 78, 44), (100 + s * 64, 12), (100 + s * 94, 12)], np.int32)], (0., 0., 0., 0.), cv2.LINE_AA)
            _line(im, [(100 + s * 22, 80), (100 + s * 22, 50)], dark, 7)
        _body(im, _oval(100, 116, 70, 46), col)
        for s in (-1, 1):
            _eye(im, 100 + s * 22, 46, 14, 0)
        _line(im, _oval(100, 120, 24, 14, 12, 0.3, 2.8), K, 6)
    elif name == "dragon":
        _fill(im, [(52, 90), (6, 20), (80, 44), (100, 80)], (255, 120, 40))
        _fill(im, [(56, 130), (4, 168), (70, 164)], dark)
        _body(im, _oval(92, 122, 62, 56), col)
        _body(im, _oval(138, 78, 50, 40), col)
        _fill(im, _oval(96, 140, 36, 32), (250, 235, 170))
        for x in (108, 130):
            _fill(im, [(x, 48), (x + 8, 18), (x + 18, 46)], (255, 230, 120))
        _eye(im, 144, 66, 13)
        _disc(im, (178, 80), 5, K)
        _line(im, [(140, 98), (182, 96)], K, 5)
    elif name == "anvil":
        _body(im, [(20, 50), (190, 50), (184, 88), (136, 104), (136, 130), (166, 168), (40, 168), (70, 130), (70, 104), (28, 92)], col)
        _fill(im, _rect(28, 56, 184, 68), light)
    elif name == "elephant":
        _body(im, _oval(84, 110, 78, 62), col)
        for x in (36, 74, 112):
            _body(im, _rect(x - 14, 140, x + 14, 192), col)
        _body(im, _oval(142, 76, 46, 44), col)
        _line(im, [(172, 90), (186, 120), (182, 156), (170, 168)], dark, 22)
        _line(im, [(172, 90), (186, 120), (182, 156), (170, 168)], col, 16)
        _fill(im, _oval(112, 76, 28, 40), dark)
        _fill(im, _oval(112, 78, 21, 32), (235, 160, 175))
        _fill(im, [(156, 110), (190, 102), (162, 122)], W)
        _eye(im, 152, 66, 10)
    elif name == "car":
        _fill(im, [(52, 96), (74, 56), (134, 56), (160, 96)], dark)
        _fill(im, [(62, 94), (80, 64), (102, 64), (102, 94)], (170, 225, 255))
        _fill(im, [(110, 94), (110, 64), (130, 64), (148, 94)], (170, 225, 255))
        _body(im, [(8, 98), (30, 92), (176, 92), (194, 112), (194, 142), (8, 142)], col)
        for x in (50, 152):
            _disc(im, (x, 144), 25, K)
            _disc(im, (x, 144), 12, (190, 196, 210))
        _disc(im, (186, 114), 8, (255, 240, 150))
    elif name == "rocket":
        _fill(im, [(66, 150), (30, 190), (74, 178)], (230, 50, 60))
        _fill(im, [(134, 150), (170, 190), (126, 178)], (230, 50, 60))
        _fill(im, [(80, 176), (120, 176), (100, 200)], (255, 170, 40))
        _body(im, np.vstack([_oval(100, 100, 42, 94, 30, math.pi, 2 * math.pi), [(138, 176), (62, 176)]]), col)
        _fill(im, _oval(100, 62, 30, 56, 20, math.pi, 2 * math.pi), (230, 50, 60))
        _disc(im, (100, 100), 20, dark)
        _disc(im, (100, 100), 14, (120, 210, 255))
    elif name == "moon":
        _disc(im, (100, 100), 97, dark)
        _disc(im, (100, 100), 91, col)
        for x, y, r in ((66, 60, 20), (130, 80, 26), (80, 132, 24), (140, 146, 14), (38, 104, 11), (110, 34, 10)):
            _disc(im, (x, y), r, mix(col, K, 0.28))
            _disc(im, (x + 2, y + 3), r * 0.8, mix(col, K, 0.17))
    elif name == "sun":
        a = np.arange(32) * math.pi / 16
        r = np.where(np.arange(32) % 2, 74, 99)
        _fill(im, np.stack([100 + r * np.cos(a), 100 + r * np.sin(a)], 1), (255, 130, 20))
        _disc(im, (100, 100), 72, col)
        _eye(im, 76, 88, 13, 0)
        _eye(im, 124, 88, 13, 0)
        _line(im, _oval(100, 108, 30, 24, 14, 0.2, 2.9), K, 6)
    elif name == "earth":
        _disc(im, (100, 100), 96, dark)
        _disc(im, (100, 100), 91, col)
        for p in ([(46, 40), (92, 26), (104, 62), (76, 92), (44, 82)], [(80, 100), (116, 106), (104, 166), (84, 146)],
                  [(128, 44), (166, 54), (182, 96), (150, 108), (128, 82)], [(140, 122), (168, 122), (156, 150)]):
            _fill(im, p, (80, 200, 90))
        _fill(im, _oval(100, 14, 34, 8), W)
        _fill(im, _oval(100, 187, 30, 7), W)
    elif name == "galaxy":
        for s in (0, math.pi):
            t = np.linspace(0, 1, 60)
            for w, c in ((26, mix(col, K, 0.4)), (14, col), (5, W)):
                for k in range(0, 60):
                    a, d = s + t[k] * 4.4, 12 + 82 * t[k]
                    _disc(im, (100 + d * math.cos(a), 100 + d * 0.92 * math.sin(a)), w * (1.1 - t[k] * .75) * .55, c)
        _disc(im, (100, 100), 24, (255, 240, 200))
    elif name == "snowman":
        for y, r in ((142, 54), (76, 42)):
            _disc(im, (100, y), r, (170, 195, 225))
            _disc(im, (99, y - 2), r - 5, col)
        _line(im, [(52, 124), (14, 92)], (120, 76, 44), 7)
        _line(im, [(148, 124), (186, 92)], (120, 76, 44), 7)
        _fill(im, _rect(58, 34, 142, 44), K)
        _fill(im, _rect(72, 2, 128, 38), K)
        _fill(im, _rect(72, 26, 128, 35), (220, 40, 50))
        for x in (86, 114):
            _disc(im, (x, 68), 6, K)
        _fill(im, [(98, 76), (98, 88), (140, 86)], (255, 130, 30))
        _fill(im, _rect(64, 102, 136, 115), (220, 40, 50))
        for y in (132, 150, 168):
            _disc(im, (100, y), 5, K)
    elif name == "castle":
        _body(im, _rect(22, 96, 178, 194), col, 0.97)
        for x in (10, 78, 146):
            _body(im, _rect(x, 60 if x != 78 else 36, x + 44, 194), mix(col, W, 0.12), 0.96)
            y = 60 if x != 78 else 36
            for k in range(3):
                _fill(im, _rect(x + k * 16, y - 13, x + 11 + k * 16, y + 2), dark)
        _fill(im, np.vstack([_oval(100, 160, 17, 24, 16, math.pi, 2 * math.pi), [(117, 194), (83, 194)]]), (110, 70, 35))
        for x in (32, 168, 100):
            _fill(im, _oval(x, 92 if x != 100 else 72, 6, 11), (110, 70, 35))
        _line(im, [(100, 24), (100, 2)], (120, 76, 44), 4)
        _fill(im, [(100, 2), (128, 9), (100, 17)], (230, 50, 60))
    elif name == "house":
        _body(im, _rect(34, 90, 166, 194), (250, 222, 170), 0.97)
        _fill(im, _rect(132, 22, 154, 70), (150, 80, 60))
        _body(im, [(100, 14), (192, 98), (8, 98)], col, 0.94)
        _fill(im, _rect(84, 134, 116, 194), (140, 80, 44))
        _disc(im, (110, 166), 4, (255, 220, 80))
        for x in (46, 128):
            _fill(im, _rect(x, 116, x + 28, 144), (130, 210, 255))
            _line(im, [(x + 14, 116), (x + 14, 144)], W, 4)
            _line(im, [(x, 130), (x + 28, 130)], W, 4)
    elif name == "icecream":
        _body(im, [(52, 104), (148, 104), (100, 198)], (222, 160, 90))
        for k in range(4):
            _line(im, [(62 + k * 24, 106), (82 + k * 14, 160)], (170, 110, 50), 3)
            _line(im, [(138 - k * 24, 106), (118 - k * 14, 160)], (170, 110, 50), 3)
        for x, y, c in ((70, 84, (150, 235, 200)), (130, 84, (255, 235, 180)), (100, 46, col)):
            _disc(im, (x, y), 37, mix(c, K, 0.3))
            _disc(im, (x, y), 33, c)
        _disc(im, (100, 10), 10, (225, 30, 50))
    elif name == "cake":
        for x0, x1, y0, y1, c in ((14, 186, 118, 192, (250, 226, 180)), (40, 160, 58, 120, (190, 120, 80))):
            _body(im, _rect(x0, y0, x1, y1), c, 0.97)
            n = int((x1 - x0) / 20)
            _fill(im, _rect(x0, y0, x1, y0 + 16), col)
            for k in range(n):
                _fill(im, _oval(x0 + 10 + k * (x1 - x0 - 20) / (n - 1), y0 + 16, 11, 8 + 7 * (k % 2)), col)
        for k in range(3):
            x = 70 + k * 30
            _fill(im, _rect(x - 4, 28, x + 4, 58), [(90, 200, 255), (255, 220, 60), (140, 240, 120)][k])
            _fill(im, _oval(x, 18, 6, 11), (255, 160, 30))
    elif name == "robot":
        _line(im, [(100, 30), (100, 8)], dark, 6)
        _disc(im, (100, 8), 8, (255, 70, 70))
        _body(im, _rect(46, 28, 154, 96), col)
        for x in (20, 154):
            _body(im, _rect(x, 112, x + 26, 164), col)
        for x in (58, 108):
            _body(im, _rect(x, 168, x + 34, 198), col)
        _body(im, _rect(44, 102, 156, 172), mix(col, K, 0.12))
        for x in (76, 124):
            _disc(im, (x, 58), 15, (30, 40, 60))
            _disc(im, (x, 58), 9, (90, 255, 220))
        _fill(im, _rect(72, 80, 128, 87), (30, 40, 60))
        for k, c in enumerate(((255, 90, 90), (255, 220, 60), (90, 240, 120))):
            _disc(im, (74 + k * 26, 126), 8, c)
    elif name == "pyramid":
        _fill(im, [(100, 8), (198, 190), (2, 190)], dark)
        _fill(im, [(100, 12), (124, 188), (6, 188)], col)
        _fill(im, [(100, 12), (194, 188), (124, 188)], mix(col, K, 0.2))
        for k in range(1, 7):
            y = 12 + k * 25
            _line(im, [(100 - (y - 12) * .53, y), (100 + (y - 12) * .53, y)], dark, 3)
    elif name == "tree":
        _fill(im, _rect(86, 168, 114, 198), (130, 80, 44))
        for k in range(3):
            y = 24 + k * 44
            _body(im, [(100, y), (100 + 46 + k * 22, y + 66), (100 - 46 - k * 22, y + 66)], mix(col, W, 0.06 * k), 0.95)
        for k, (x, y) in enumerate(((84, 72), (116, 84), (70, 116), (104, 122), (136, 126), (56, 160), (92, 158), (126, 162), (150, 164))):
            _disc(im, (x, y), 8, [(255, 70, 80), (255, 215, 60), (90, 180, 255)][k % 3])
        s = np.arange(10) * math.pi / 5 - math.pi / 2
        r = np.where(np.arange(10) % 2, 8, 20)
        _fill(im, np.stack([100 + r * np.cos(s), 20 + r * np.sin(s)], 1), (255, 220, 60))
    elif name == "trap":
        _body(im, _rect(4, 66, 196, 134), col, 0.95)
        _line(im, _rect(18, 76, 100, 124), (190, 196, 210), 8, True)
        _line(im, [(100, 100), (160, 100)], (190, 196, 210), 6)
        _fill(im, _rect(144, 84, 178, 116), (255, 205, 50))
    elif name in ("crate", "gift", "ice", "brick", "tnt"):
        y0, y1 = (44, 156) if name == "brick" else (8, 192)
        _body(im, _rect(6, y0, 194, y1), col, 0.94)
        if name == "crate":
            _line(im, _rect(22, 24, 178, 176), dark, 8, True)
            _line(im, [(24, 26), (176, 174)], dark, 13)
        elif name == "gift":
            _fill(im, _rect(86, 12, 114, 188), (255, 225, 90))
            _fill(im, _rect(12, 86, 188, 114), (255, 225, 90))
        elif name == "ice":
            _fill(im, [(24, 60), (60, 24), (84, 24), (24, 84)], W)
            _line(im, [(120, 170), (170, 120)], light, 8)
        elif name == "brick":
            _fill(im, _rect(18, 54, 182, 66), light)
        else:
            _fill(im, _rect(12, 70, 188, 130), (250, 240, 225))
            _tnt(im)
    elif name == "burger":
        _fill(im, np.vstack([_oval(100, 84, 92, 68, 30, math.pi, 2 * math.pi), [(192, 92), (8, 92)]]), col)
        for x, y in ((62, 48), (100, 34), (138, 50), (84, 64), (120, 66)):
            _fill(im, _oval(x, y, 6, 4), (255, 240, 200))
        _fill(im, _rect(4, 92, 196, 106), (90, 200, 70))
        _fill(im, [(14, 106), (186, 106), (150, 126), (120, 108), (90, 128), (60, 108)], (255, 205, 50))
        _fill(im, _rect(10, 112, 190, 136), (110, 56, 34))
        _fill(im, np.vstack([[(12, 140), (188, 140)], _oval(100, 146, 88, 36, 20, 0, math.pi)]), col)
    elif name == "apple":
        for s in (-1, 1):
            _fill(im, _oval(100 + s * 34, 112, 58, 78), dark)
        for s in (-1, 1):
            _fill(im, _oval(100 + s * 34, 110, 52, 72), col)
        _line(im, [(100, 46), (108, 12)], (110, 66, 36), 9)
        _fill(im, _oval(134, 22, 26, 11), (90, 200, 70))
        _fill(im, _oval(58, 82, 13, 22), light)
    elif name == "strawberry":
        _body(im, np.vstack([_oval(100, 76, 78, 46, 24, math.pi, 2 * math.pi), [(172, 110), (124, 184), (100, 196), (76, 184), (28, 110)]]), col)
        for k in range(14):
            _fill(im, _oval(54 + (k * 37) % 96, 80 + (k * 23) % 92, 4, 6), (255, 230, 120))
        for a in (-0.9, -0.3, 0.3, 0.9):
            _fill(im, [(92, 40), (108, 40), (100 + 80 * math.sin(a), 30 + 44 * math.cos(a) * .6)], (80, 190, 70))
    elif name == "doll":
        _body(im, np.vstack([_oval(100, 58, 50, 54, 24, math.pi * 0.86, math.pi * 2.14), [(164, 112)], _oval(100, 144, 72, 52, 24, 0, math.pi), [(36, 112)]]), col, 0.95)
        _disc(im, (100, 58), 34, (255, 222, 190))
        _fill(im, _oval(100, 34, 32, 16, 20, math.pi, 2 * math.pi), (110, 60, 30))
        for s in (-1, 1):
            _disc(im, (100 + s * 13, 58), 5, K)
            _disc(im, (100 + s * 21, 68), 5, (255, 140, 140))
        _line(im, _oval(100, 66, 10, 8, 10, 0.3, 2.8), (200, 40, 50), 4)
        _fill(im, _oval(100, 142, 46, 38), (255, 214, 70))
        for k in range(5):
            a = k * 2 * math.pi / 5 - math.pi / 2
            _disc(im, (100 + 17 * math.cos(a), 142 + 17 * math.sin(a)), 12, (235, 60, 80))
        _disc(im, (100, 142), 9, W)
    return _done(im, size)


def _tnt(im):
    for x, ch in ((24, "T"), (80, "N"), (136, "T")):
        if ch == "T":
            _fill(im, _rect(x, 80, x + 42, 91), K)
            _fill(im, _rect(x + 15, 80, x + 27, 122), K)
        else:
            _fill(im, _rect(x, 80, x + 11, 122), K)
            _fill(im, _rect(x + 30, 80, x + 41, 122), K)
            _fill(im, [(x, 80), (x + 13, 80), (x + 41, 122), (x + 28, 122)], K)
