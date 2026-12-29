"""Small pictures of experiments, to judge them before they go into a video: lab_look.py OUT.jpg KEY[:round,round] ... (Blender)"""
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.dirname(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import lab_goal as LG  # noqa: E402
import lab_make as LM  # noqa: E402


def look(key, out, at=(.12, .35, .6, .95), res=(640, 360), engine=None, rounds=None):
    ks, rows = LG.levels(key)[0], []
    work = out + "_work"
    os.makedirs(work, exist_ok=True)
    for j in (rounds or [0, len(ks) - 1]):
        stem = os.path.join(work, f"r{j}")
        r = LG.play(key, ks[j], stem)
        F = [int(q * (r["frames"] - 1)) for q in at]
        fd = stem + "_f"
        os.makedirs(fd, exist_ok=True)
        for f in os.listdir(fd):
            os.remove(os.path.join(fd, f))
        LM.blender(dict(category="lab", scene=stem + ".json", sim=stem + ".npz", seed=1, fps=30, res=list(res), engine=engine or os.environ.get("STUDIO3D_ENGINE", "CYCLES"), samples=12,
                        motion_blur=False, look="AgX - Medium High Contrast", out=fd, frame_list=F), stem + "_job.json")
        rows.append(np.hstack([cv2.imread(os.path.join(fd, f"f_{f:05d}.png")) for f in F]))
        print(key, ks[j], r["frames"], round(r["goal"], 2), flush=True)
    im = np.vstack(rows)
    cv2.putText(im, key, (8, 22), 0, .6, (0, 0, 0), 3)
    cv2.putText(im, key, (8, 22), 0, .6, (255, 255, 255), 1)
    cv2.imwrite(out, im)


if __name__ == "__main__":
    for k in sys.argv[2:]:
        look(k, os.path.abspath(sys.argv[1]).replace(".jpg", "_" + k[5:].split("@")[0] + ".jpg"))
