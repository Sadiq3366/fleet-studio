"""Marble Run category, host side: plans races (physics runs here once), HUD, sound, titles."""
import os

import numpy as np

import marble_sim as ms
from hud import MarbleHUD
from sound import marble_track

NAME = "marble"
LABEL = "Marble Run Simulations"
HOOKS = ["Which marble wins?", "Pick your marble *now!*", "{n} marbles. *1* winner.", "Comment your winner *below!*",
         "Who takes the *crown?*", "Guess the winner *before the finish!*", "Your marble is... *?*"]
TAGS = ["marble race", "marble run", "marble racing", "3d marble race", "satisfying", "marble run simulation",
        "asmr marble", "marble race tournament", "blender marble race", "physics simulation", "oddly satisfying"]


def plan_clip(seed, opts, fps, work, idx):
    """simulate one race -> npz + the facts the rest of the pipeline needs."""
    sim = ms.run(seed, opts, fps)
    path = os.path.join(work, f"race_{idx:03d}.npz")
    ms.save(sim, path)
    p = sim["params"]
    fin = np.asarray(sim["finish_t"], float)
    order = np.argsort(fin)
    win = p["names"][int(order[0])]
    gap = float(fin[order[1]] - fin[order[0]]) if len(order) > 1 else 0.0
    rng = np.random.default_rng([seed, 3])
    hook = str(rng.choice(HOOKS)).replace("{n}", str(p["n"]))
    return {"category": NAME, "seed": seed, "frames": int(sim["frames"]), "fps": fps, "data": os.path.basename(path),
            "theme": p["theme"], "label": ms.THEMES[p["theme"]]["label"], "hook": hook, "winner": win, "gap": gap,
            "marbles": p["n"], "climax_frame": int(min(sim["frames"] - 1, max(0, fin[order[0]] * fps - 0.15 * fps))),
            "chapter": f"{ms.THEMES[p['theme']]['label']} - {p['n']} marbles", "track_len": round(sim["track"].L)}


def blender_job(clip, work):
    return {"category": NAME, "sim": os.path.join(work, clip["data"])}


def _sim(clip, work, cache={}):                           # noqa: B006 - tiny per-process cache
    key = os.path.join(work, clip["data"])
    if key not in cache:
        cache.clear()
        cache[key] = ms.load(key)
    return cache[key]


def hud(clip, work, W, H, number=None):
    return MarbleHUD(_sim(clip, work), clip, W, H, clip["hook"], number)


def audio(clip, work, music=True):
    return marble_track(_sim(clip, work), clip["seed"], clip["frames"] / clip["fps"], music)


def title(clips, rng):
    n = len(clips)
    tight = min(clips, key=lambda c: c["gap"])
    detail = (f"{tight['winner']} Wins by {tight['gap']:.2f}s!" if tight["gap"] < 0.3 else
              f"{sum(c['marbles'] for c in clips)} Marbles Battle")
    adj = str(rng.choice(["Epic", "Insane", "Satisfying", "Ultimate", "Crazy"]))
    if n == 1:
        return f"{adj} 3D Marble Race: {clips[0]['label']} ({detail})", tight
    return f"{n} {adj} 3D Marble Races ({detail})", tight


def description(clips, chapters):
    return ("Realistic 3D marble races on hand-built tracks: loops, spirals, tunnels, bridges and boosters.\n"
            "Pick your marble before the start and comment who won!\n\n" + "\n".join(chapters) +
            "\n\nEvery race is simulated with real physics and rendered in 3D - every video is brand new.\n\n"
            "#marblerace #marblerun #satisfying #asmr #simulation")


def thumb_words(star):
    return f"*{star['winner'].upper()}* WINS?"


def theme_cycle(rng, opts):
    """a different theme for every race (shuffled, no repeats until all were used) unless one is forced."""
    if opts.get("theme") in ms.THEMES:
        while True:
            yield {"theme": opts["theme"]}
    while True:
        order = list(ms.THEMES)
        rng.shuffle(order)
        for t in order:
            yield {"theme": t}


def short_title(clip, rng):
    return str(rng.choice([f"Which marble wins? 🏆 {clip['label']}", f"Pick your marble! {clip['label']} 🔥",
                           f"{clip['marbles']} marbles, 1 winner 🏁", f"Insane marble race finish 😱"]))
