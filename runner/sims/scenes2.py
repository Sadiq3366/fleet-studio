"""Scenes of the challenge videos. A scene knows its simulation (made once, quickly), then draws any of its pictures.

    Scene.length            number of pictures
    Scene.draw(board, i)    picture i without the panel
    Scene.hud(i)            what the panel shows
    Scene.notes(notes)      sound events
"""
import math
import random

import cv2
import numpy as np

import board as B
import build
import quiz
from swarm import FPS

HOLD = 2.3                                                   # seconds the finished picture stays


def ease(u):
    u = min(1.0, max(0.0, u))
    return 1 - (1 - u) ** 3


class Scene:
    grade, points, level, of, solved = "EASY", 1, 1, 1, ()
    lead = 0

    def __init__(self, job):
        self.job = job
        self.rng = random.Random(job["seed"])
        for k in ("grade", "points", "level", "of", "solved"):
            if k in job:
                setattr(self, k, job[k])

    def base(self, **k):
        return dict(level=self.level, of=self.of, grade=self.grade, points=self.points, solved=self.solved, **k)


class Build(Scene):
    """job: format build / rewind, machine, shape, balls, sim (seed), speed, code, theme, options"""
    def __init__(self, job):
        super().__init__(job)
        j = job
        self.back = j["format"] == "rewind"
        if self.back:
            self.R = build.drain(j["shape"], j["balls"], j["sim"], j["machine"])
            self.rule, self.name = build.DRAINS[j["machine"]]
            final, self.solid = self.R.start, True
        else:
            self.R = build.simulate(j["machine"], j["shape"], j["balls"], j["sim"], j["speed"])
            q = build.M[j["machine"]]
            self.rule, self.name, self.solid = q[4], q[5], bool(q[1])
            final = self.R.pos[-1]
        self.A = self.R.arena
        self.code, self.options = j["code"], j["options"]
        self.names_ = quiz.names(j["theme"])
        self.right = self.options.index(self.code)
        self.ask = quiz.THEMES[j["theme"]][2]
        self.art = {}
        im = self.picture(1)
        self.col = quiz.colours(im, self.A, final, self.R.r)
        self.n1 = self.R.frames
        self.length = self.n1 + int(HOLD * FPS)
        self.shown = self.n1 if not self.back else int(self.R.full_at * FPS) + 10
        if self.back:
            self.length = self.shown + int(HOLD * FPS)
        h = self.rng.random()
        self.edge = (np.array(cv2.cvtColor(np.uint8([[[int(h * 179), 120, 255]]]), cv2.COLOR_HSV2RGB)[0, 0]) * .75 + 60).clip(0, 255)
        self.beam = (255, 45, 60) if not self.solid else np.array(cv2.cvtColor(np.uint8([[[int((h * 179 + 70) % 180), 170, 255]]]), cv2.COLOR_HSV2RGB)[0, 0])
        self.counts = [len(p) for p in self.R.pos]
        self.bound = max(-self.A.x0, self.A.x1)
        self.total = max(self.counts)

    def picture(self, K):
        if K not in self.art:
            self.art[K] = quiz.paint(self.code, self.A, random.Random(self.job["seed"] + 5), K)
        return self.art[K]

    def reveal(self, i):
        """seconds since the picture was finished (negative: not yet)"""
        return (i - self.shown) / FPS

    def draw(self, b, i):
        R, k = self.R, min(i, self.n1 - 1)
        n, age = self.counts[k], self.reveal(i)
        b.begin(trails=n < 500 and age < 0)
        X = R.pos[k]
        C = self.col[R.ids[k]] if self.back else self.col[:n]
        r = R.r if self.back else R.r + (max(R.r, 15.0) - R.r) * max(0.0, 1 - n / 260)
        if n < 700 and age < 0:                              # single dark balls must be seen
            C = np.maximum(C, 0) * 1.0
            low = C.max(1) < 110
            C[low] = C[low] + (110 - C[low].max(1))[:, None]
        if age < .5:
            b.balls(X, r, C)
        if age < 0:
            b.segs(R.segs[k], self.solid, self.beam)
        gate = 1.0
        if R.tick and not self.back:
            d = min([k / FPS - q for q in R.tick if k / FPS >= q] or [9])
            gate = 1 + .9 * max(0, 1 - d / .3)
        b.wall(self.A.pts, np.clip(self.edge * gate, 0, 255), 6 * gate)
        if age >= 0:
            self.finish(b, age)
        b.glow(.85 * max(.12, 1 - n / 1400) if age < 0 else .10)

    def finish(self, b, age):
        """balls melt into the clean picture, it jumps once, light runs around the wall"""
        K = b.S
        z = 1 + .045 * math.exp(-5 * age) * math.sin(16 * age)
        key = ("fin", K)
        if key not in self.art:
            im = quiz.paint(self.code, self.A, random.Random(self.job["seed"] + 5), K)
            m = np.zeros(im.shape[:2], np.uint8)
            cv2.fillPoly(m, [np.round((self.A.pts - (self.A.x0, self.A.y0)) * K * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
            self.art[key] = (im, m)
        im, m = self.art[key]
        if abs(z - 1) > .002:
            M = cv2.getRotationMatrix2D((im.shape[1] / 2, im.shape[0] / 2), 0, z)
            im = cv2.warpAffine(im, M, (im.shape[1], im.shape[0]), borderMode=cv2.BORDER_REPLICATE)
        b.paste(im, m, self.A.x0, self.A.y0, ease(age / .45))
        c = np.asarray(self.A.pts)
        for q in (0, .16):
            u = (age - q) / .7
            if 0 < u < 1:
                b.line(c * (1 + .28 * ease(u)), np.asarray(B.YELLOW) * (1 - u), 9 * (1 - u) + 1, True)
        b.wall(self.A.pts, (255, 255, 255), 8)

    def hud(self, i):
        k = min(i, self.n1 - 1)
        n, age = self.counts[k], self.reveal(i)
        if age >= 0:
            n = self.total
        return self.base(rule=self.rule, label="BALLS", number=f"{n:,}", pulse=0, ask=self.ask, options=self.options, names=[self.names_[c] for c in self.options],
                         right=self.right if age >= .12 else None, age=age - .12, fill=n / self.total, bonus=3 if n < .25 * self.total else 2 if n < .6 * self.total else 1)

    def notes(self, N):
        end = self.shown / FPS
        for t, x, g, big in self.R.ev:
            if t < end - .15:
                N.hit(t, x, g * (.7 if self.back else 1), min(1.0, t / end), big)
        for t in self.R.tick:
            N.hit(t, 0, 1.0, min(1.0, t / end), True)
        for q in range(4):
            N.hit(end + .02 + q * .1, 0, 1.0, .5 + q * .2, True)

    thumb_at = .80

    def best(self):
        """the picture for the thumbnail: nearly finished, the machine still working"""
        if self.back:
            return int(self.shown * .80)
        want = .80 * self.total
        return next(i for i, n in enumerate(self.counts) if n >= want)

    def chapter(self):
        return f"{self.name} ({self.total:,} balls)"
