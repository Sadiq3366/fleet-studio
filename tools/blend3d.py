"""blend3d.py WORKER OF OUTDIR [names]: plays combinations of the idea mixer, judges them, draws one strip of 6 pictures each.
Only what the judge accepts is drawn; the strips are then looked at by a person before a combination may be used."""
import json
import os
import random
import shutil
import sys
import time

R = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(R, "runner", "studio3d"))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

import lab_blend as B  # noqa: E402
import lab_direct as LD  # noqa: E402
import lab_goal as LG  # noqa: E402
import lab_make as LM  # noqa: E402

k, m, out = int(sys.argv[1]), int(sys.argv[2]), os.path.abspath(sys.argv[3])
names = [n for n in sys.argv[4:]] or B.NAMES
if len(names) == 1 and names[0].endswith("*"):
    names = [n for n in B.NAMES if n.startswith(names[0][:-1])]
os.makedirs(out, exist_ok=True)
names = sorted(names)
random.Random(1).shuffle(names)                              # slow kinds are spread over the machines
for full in names[k::m]:
    n, _, var = full.partition("~")                          # "lawn~3" = only this variant
    t0, W = time.time(), os.path.join(out, "_w")
    os.makedirs(W, exist_ok=True)
    try:
        rng = random.Random(full)
        T = LD.theme(dict(videos=[], used=[]), rng)
        key = LD.dress(f"goal:{n}~{var or rng.randrange(60)}", {}, [], None, rng, T)
        K = LG.levels(key)[0]
        S = [f"{W}/r{i}" for i in range(len(K))]
        r = [LG.play(key, x, s) for x, s in zip(K, S)]
        why, keep, score, facts = LD.judge(r, S, LG.ALL[n]["kind"])
        row = dict(name=full, key=key, why=why, keep=keep, score=round(score, 2), facts=facts, sec=[round(q["frames"] / 30, 1) for q in r], play=round(time.time() - t0))
        if not why:
            LD.frame(S)
            L = len(K) - 1
            Q = [(0, .55), (0, .98), (L // 2 + (L > 2) * 0, .98), (L, .25), (L, .5), (L, .98)]
            D = {}
            for i, p in Q:
                D.setdefault(i, set()).add(int(p * (r[i]["frames"] - 1)))
            P_ = {}
            for i, F in D.items():
                LM.blender(dict(category="lab", scene=S[i] + ".json", sim=S[i] + ".npz", seed=1, fps=30, res=[480, 270], engine="CYCLES", samples=8, motion_blur=False,
                                look="AgX - Medium High Contrast", out=S[i] + "_f", frame_list=sorted(F)), S[i] + "_job.json")
                for f in F:
                    P_[i, f] = cv2.imread(f"{S[i]}_f/f_{f:05d}.png")
            im = np.hstack([P_[i, int(p * (r[i]["frames"] - 1))] for i, p in Q])
            cv2.putText(im, f"{full}  {score:.1f}", (8, 24), 0, .75, (0, 0, 255), 2)
            cv2.imwrite(os.path.join(out, full.replace("~", "_") + ".jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 88])
        row["time"] = round(time.time() - t0)
    except Exception as e:                                   # noqa: BLE001
        row = dict(name=full, why="error " + repr(e)[-300:], time=round(time.time() - t0))
    with open(os.path.join(out, f"log{k}.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)
    shutil.rmtree(W, ignore_errors=True)
