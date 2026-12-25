"""Checks every idea of the lab library by playing it: python lab_ideas.py OUT.csv [part/parts]

An idea is kept only if: nothing goes through a wall, the numbers stay sane, something is in view for at least 1.5 s,
and the setting really changes what happens (the first and the last round end differently)."""
import csv
import glob
import os
import sys
import time

import numpy as np

import lab_scenes as LS


def outcome(key, k):
    w, _, T, _ = LS.make(key, k, light=True)
    path = []

    def watch(w, t):
        z = w.x[:, 2]
        v = (z > -.5) & (np.abs(w.x[:, 0]) < 2.2)
        path.append((v.mean(), np.clip(z, -.5, 3).mean(), np.clip(np.hypot(w.x[:, 0], w.x[:, 1]), 0, 2).mean()))
        return LS.calm(w, t)
    F = w.run(T, watch=watch)
    p = np.array(path)
    seen = float((p[:, 0] > .15).sum() / 30)
    bad = "" if np.isfinite(w.x).all() and np.abs(w.v).max() < 60 else "exploded"
    d = w.deepest() if not bad else 9
    if not bad and d > .6:
        bad = f"through a wall ({d:.2f})"
    n = int(T * 30)
    p = np.vstack([p, np.repeat(p[-1:], max(0, n - len(p)), 0)])[:n]
    return bad, seen, p, len(F["events"])


def check(key):
    ks, lab = LS.levels(key)
    a, b = outcome(key, ks[0]), outcome(key, ks[-1])
    why = a[0] or b[0]
    diff = float(np.abs(a[2][20:] - b[2][20:]).mean(0) @ [1, 1, 1])
    if not why and (min(a[1], b[1]) < 1.15 or a[1] + b[1] < 3.0):
        why = "out of view too soon"
    if not why and diff < .16:
        why = "the setting changes nothing"
    return dict(key=key, ok=not why, why=why, difference=round(diff, 2), seen=round(min(a[1], b[1]), 1))


if __name__ == "__main__":
    i, n = map(int, (sys.argv[2] if len(sys.argv) > 2 else "0/1").split("/"))
    t0, rows = time.time(), []
    lim = float(sys.argv[3]) if len(sys.argv) > 3 else 1e9
    out = sys.argv[1]
    done = {r["key"] for q in glob.glob(os.path.join(os.path.dirname(os.path.abspath(out)), "*.csv")) for r in csv.DictReader(open(q, encoding="utf-8"))}
    f = open(out, "a", newline="", encoding="utf-8")
    c = csv.DictWriter(f, ["key", "ok", "why", "difference", "seen"])
    if not f.tell():
        c.writeheader()
    for key, *_ in LS.ideas()[i::n]:
        if key in done:
            continue
        if time.time() - t0 > lim:
            break
        try:
            c.writerow(check(key))
        except Exception as e:                               # noqa: BLE001
            c.writerow(dict(key=key, ok=False, why=f"error {type(e).__name__}: {str(e)[:80]}", difference=0, seen=0))
        f.flush()
