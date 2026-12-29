"""Runs EVERY part of a planned 3D video without Blender (plain pictures instead): signs, fades, sound, title, checks, Short.
test_video3d.py WORK   (WORK = folder made by lab_video.py plan). A crash in any part shows up within about a minute."""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runner", "studio3d"))
import lab_check  # noqa: E402
import lab_make as LM  # noqa: E402
import lab_video as V  # noqa: E402

GREY = 120


def fake(job, path):
    os.makedirs(job["out"], exist_ok=True)
    W, H = job["res"]
    n = len(np.load(job["sim"])["pos"])
    with open(os.path.join(job["out"], "info.json"), "w", encoding="utf-8") as f:
        json.dump(dict(boxes=[[.25, .75, .25, .75]] * n), f)
    for x in job["frame_list"]:
        assert x < n, (x, n)
        im = np.full((H, W, 3) if x < 0 else (H // 2, W // 2, 3), GREY, np.uint8)
        if x >= 0:
            cv2.circle(im, (20 + 7 * x % (W // 2 - 40), H // 4), 18, (0, 0, 255), -1)
        cv2.imwrite(os.path.join(job["out"], f"f_{x:05d}.png"), im)


work = os.path.abspath(sys.argv[1])
LM.blender = fake
P = V.load(work)
LM.RES[P["res"]] = (640, 360)                                # small pictures: only the program is tested, not the look


def one(c):
    V.chunk(work, c, log=lambda *m: None)


if __name__ != "__main__":
    raise SystemExit
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
with ThreadPoolExecutor(4) as ex:
    list(ex.map(one, range(len(P["chunks"]))))
print(V.finish(work)["title"])
cap, t, bad = cv2.VideoCapture(os.path.join(work, "video.mp4")), 0, []
for s in P["scenes"]:                                        # the sign is there in slow motion and nowhere else
    for j, r in enumerate(s["rounds"]):
        for f in sorted({3, r["frames"] // 2, *([20, r["slow_until"] + 20] if r.get("replay") else [])}):
            if f >= r["frames"] - 10:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, t + f)
            im = cap.read()[1].astype(int)
            H, W = im.shape[:2]
            q = im[int(H * .032):int(H * .106), int(W * .4):int(W * .6)]
            sign = ((q[..., 2] - q[..., 0]) > 90).mean() > .2
            want = bool(r.get("replay")) and 8 < f < r["slow_until"]
            if sign != want and not (r.get("replay") and (f <= 8 or abs(f - r["slow_until"]) < 10)):
                bad.append((s["name"], j, f, "sign" if sign else "no sign"))
        t += r["frames"]
print("frames", t, int(cap.get(7)), "| wrong signs:", bad)
c = lab_check.check(work)[1]
print("errors", c["decode_errors"], "black", c["black"], "frozen", c["frozen"], c["loud"])
print("Short:", V.short(work))
assert not bad and t == int(cap.get(7)) and not c["black"] and not c["decode_errors"]
print("EVERY PART OK")
