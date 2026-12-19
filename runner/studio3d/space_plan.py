"""Space & Universe: every random choice of a scene, made once on the host and handed to Blender as JSON."""
import random

SCENES = ["solar", "planet", "blackhole", "galaxy", "nebula", "asteroids"]
PALETTES = {                                           # nebula / galaxy / accent colours
    "cosmic": [(0.55, 0.2, 1.0), (0.1, 0.45, 1.0), (1.0, 0.3, 0.6)],
    "fire": [(1.0, 0.35, 0.08), (1.0, 0.75, 0.25), (0.75, 0.08, 0.15)],
    "ice": [(0.25, 0.8, 1.0), (0.5, 0.55, 1.0), (0.85, 0.95, 1.0)],
    "emerald": [(0.1, 0.9, 0.6), (0.1, 0.5, 0.9), (0.6, 1.0, 0.4)],
    "sunset": [(1.0, 0.45, 0.3), (0.65, 0.2, 0.8), (1.0, 0.8, 0.45)],
}
PLANET_KINDS = ["gas", "rocky", "ocean", "lava", "ice", "gas"]
SYL = ["ka", "ze", "ro", "vi", "an", "tu", "lo", "mir", "sa", "ne", "xa", "or", "el", "dra", "phy", "qu", "ion", "ty"]


def name(r):
    s = "".join(r.choice(SYL) for _ in range(r.randint(2, 3))).capitalize()
    return s + (f"-{r.randint(2, 99)}" if r.random() < 0.5 else "")


def params(seed, opts, fps):
    r = random.Random(seed)
    kinds = [k for k in (opts.get("scenes") or SCENES) if k in SCENES] or SCENES
    kind = opts.get("kind") if opts.get("kind") in SCENES else r.choice(kinds)
    pal_name = opts.get("theme") if opts.get("theme") in PALETTES else r.choice(list(PALETTES))
    secs = float(opts.get("seconds") or r.uniform(44, 58))
    speed = float(opts.get("speed") or 1.0)
    density = float(opts.get("count") or 1.0)                 # object count multiplier (dashboard "object count")
    p = {"kind": kind, "palette": pal_name, "colors": PALETTES[pal_name], "seconds": secs, "frames": int(secs * fps),
         "fps": fps, "speed": speed, "density": density, "seed": seed, "camera": opts.get("camera") or "mixed",
         "light": float(opts.get("light") or 1.0), "stars": float(opts.get("stars") or 1.0)}
    nm = name(r)
    if kind == "solar":
        n = r.randint(4, 7)
        planets, R = [], r.uniform(4.5, 6.0)
        for i in range(n):
            R += r.uniform(2.2, 4.0)
            planets.append({"kind": r.choice(PLANET_KINDS), "orbit": R, "size": r.uniform(0.25, 0.9) * (1.6 if r.random() < 0.3 else 1),
                            "phase": r.uniform(0, 6.283), "speed": 0.9 / (R ** 1.5) * 18, "ring": r.random() < 0.3,
                            "tilt": r.uniform(-0.05, 0.05), "seed": r.randint(1, 10 ** 6), "spin": r.uniform(0.3, 1.2)})
        star_t = r.choice([(1.0, 0.85, 0.6), (1.0, 0.6, 0.3), (0.75, 0.85, 1.0), (1.0, 0.95, 0.85)])
        p.update(planets=planets, star_color=star_t, star_size=r.uniform(2.0, 3.0), name=nm,
                 title=f"The {nm} System", sub=f"{n} worlds orbiting one star")
    elif kind == "planet":
        pk = opts.get("world") if opts.get("world") in PLANET_KINDS else r.choice(PLANET_KINDS)
        p.update(planet={"kind": pk, "size": 3.0, "ring": pk == "gas" and r.random() < 0.6 or r.random() < 0.15,
                         "seed": r.randint(1, 10 ** 6), "spin": r.uniform(0.15, 0.4), "tilt": r.uniform(-0.45, 0.45)},
                 moons=r.randint(0, 3), sun_angle=r.uniform(-1.2, 1.2), name=nm,
                 title=f"Planet {nm}",
                 sub={"gas": "A giant made of swirling gas", "rocky": "A cratered world of rock and dust",
                      "ocean": "An ocean world wrapped in clouds", "lava": "A world of molten rock",
                      "ice": "A frozen world of ice"}[pk])
    elif kind == "blackhole":
        p.update(disk_tilt=r.uniform(0.06, 0.22), spin=r.choice([-1, 1]), hot=r.choice([(1.0, 0.75, 0.45), (1.0, 0.55, 0.25), (0.85, 0.8, 1.0)]),
                 name=nm, title="Black Hole", sub=r.choice(["Not even light escapes", "Light bends around it",
                                                             "A star's last breath, crushed to a point"]))
    elif kind == "galaxy":
        p.update(arms=r.randint(2, 4), pitch=r.uniform(0.18, 0.32), points=int(150000 * min(2.0, density)),
                 bulge=r.uniform(0.15, 0.3), name=nm, title=f"The {nm} Galaxy",
                 sub=r.choice(["Billions of stars in a slow spiral", "A spiral of stars and dust", "An island universe"]))
    elif kind == "nebula":
        p.update(cards=int(8 * min(1.6, density)), name=nm, title=f"The {nm} Nebula",
                 sub=r.choice(["A cloud where stars are born", "Glowing gas lit by young stars", "Dust and light across light years"]))
    else:
        p.update(rocks=int(700 * min(2.0, density)), host=r.choice(PLANET_KINDS), name=nm, title="Asteroid Belt",
                 sub=r.choice(["Millions of rocks left over from planet building", "A river of ancient rock"]))
    # captions + sound cues (the HUD + soundtrack read these)
    t0 = r.uniform(4.5, 7.0)
    p["captions"] = [{"t0": t0, "t1": min(secs - 1.0, t0 + r.uniform(6, 8)), "title": p["title"], "sub": p["sub"]}]
    p["sound"] = [[0.2, "whoosh", 0.8], [t0, "chime", 0.8, 76 + r.choice([0, 3, 5, 7])]]
    if kind == "blackhole":
        p["sound"] += [[1.0, "boom", 0.9], [2.0, "rumble", 0.8, secs - 4]]
    if kind == "asteroids":
        p["sound"] += [[secs * 0.45, "whoosh", 0.7]]
    return p
