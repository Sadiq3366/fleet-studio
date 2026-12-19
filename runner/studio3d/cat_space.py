"""Space & Universe category, host side: plans scenes (space_plan), HUD captions, ambient soundtrack, titles."""
import space_plan as SP
from hud import SpaceHUD
from sound import space_track

NAME = "space"
LABEL = "Space & Universe Simulations"
TAGS = ["space", "universe", "black hole", "galaxy", "nebula", "planets", "solar system", "space simulation",
        "3d space", "cosmos", "relaxing space video", "space ambient", "astronomy", "space documentary visuals"]
HOOKS = {"solar": "A whole *solar system* in motion", "planet": "Have you ever seen a planet *this close?*",
         "blackhole": "What a *black hole* really looks like", "galaxy": "Fly over a *spiral galaxy*",
         "nebula": "Inside a *star nursery*", "asteroids": "Through the *asteroid belt*"}
NICE = {"solar": "Solar System", "planet": "Alien Planet", "blackhole": "Black Hole", "galaxy": "Spiral Galaxy",
        "nebula": "Nebula", "asteroids": "Asteroid Belt"}


def plan_clip(seed, opts, fps, work, idx):
    p = SP.params(seed, opts, fps)
    hook = HOOKS[p["kind"]] if idx == 0 or opts.get("short") else ""
    return {"category": NAME, "seed": seed, "frames": p["frames"], "fps": fps, "scene": p, "kind": p["kind"],
            "label": p["title"], "hook": hook, "chapter": p["title"], "climax_frame": int(p["frames"] * 0.6)}


def blender_job(clip, work):
    return {"category": NAME, "scene": clip["scene"]}


def hud(clip, work, W, H, number=None):
    info = {"fps": clip["fps"], "frames": clip["frames"], "captions": clip["scene"]["captions"]}
    return SpaceHUD(info, W, H, clip["hook"], bloom=True)


def audio(clip, work, music=True):
    info = {"fps": clip["fps"], "frames": clip["frames"], "sound": clip["scene"]["sound"]}
    return space_track(info, clip["seed"], clip["frames"] / clip["fps"], music)


def theme_cycle(rng, opts):
    """a different scene type each time (shuffled), black holes and galaxies first when possible."""
    kinds = [k for k in (opts.get("scenes") or SP.SCENES) if k in SP.SCENES] or SP.SCENES
    if opts.get("kind") in SP.SCENES:
        kinds = [opts["kind"]]
    first = True
    while True:
        order = list(kinds)
        rng.shuffle(order)
        if first:
            order.sort(key=lambda k: k not in ("blackhole", "galaxy"))
            first = False
        for k in order:
            yield {"kind": k}


def title(clips, rng):
    star = next((c for c in clips if c["scene"]["kind"] == "blackhole"), None) or next(
        (c for c in clips if c["scene"]["kind"] == "galaxy"), clips[0])
    detail = {"blackhole": "Black Hole Up Close", "galaxy": "Flying Over a Galaxy", "solar": "Alien Solar System",
              "planet": "Alien Worlds", "nebula": "Inside a Nebula", "asteroids": "Asteroid Belt Flythrough"}[star["scene"]["kind"]]
    adj = str(rng.choice(["Breathtaking", "Mind-Blowing", "Stunning", "Relaxing", "Epic"]))
    n = len(clips)
    if n == 1:
        return f"{adj} 3D Space Journey: {star['label']}", star
    return f"{n} {adj} 3D Space Scenes ({detail})", star


def description(clips, chapters):
    return ("A relaxing journey through space: alien worlds, black holes, galaxies and nebulae, rendered in 3D.\n"
            "Put on headphones and enjoy the view.\n\n" + "\n".join(chapters) +
            "\n\nAll scenes are generated procedurally and are artistic visualizations - names of systems and planets "
            "are fictional. Every video is brand new.\n\n#space #universe #blackhole #galaxy #relaxing")


def thumb_words(star):
    return {"blackhole": "*BLACK HOLE* UP CLOSE", "galaxy": "INSIDE A *GALAXY*", "solar": "AN ALIEN *SYSTEM*",
            "planet": "ALIEN *WORLD*", "nebula": "INSIDE A *NEBULA*", "asteroids": "ASTEROID *BELT*"}[star["scene"]["kind"]]


def short_title(clip, rng):
    return f"{NICE[clip['scene']['kind']]} in 3D 🌌 {clip['label']}"
