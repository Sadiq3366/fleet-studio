"""Marble Run category (inside Blender): builds the track, environment, marbles and camera from a seed.

build(job) -> Scene object with info (for overlays + sound) and update(frame) (nothing to do: all keyframed).
"""
import math

import bpy
import numpy as np
from mathutils import Vector

import common as C
import marble_sim as ms

THEMES = ms.THEMES


class Scene:
    pass


# ---------------------------------------------------------------- materials
def track_material(kind, rng, accent):
    if kind in ("wood", "driftwood"):
        m = C.mat("TrackWood", (0.4, 0.22, 0.1), rough=0.35, coat=0.5)
        tc = C.node(m, "ShaderNodeTexCoord", (-900, 0))
        mp = C.node(m, "ShaderNodeMapping", (-720, 0))
        mp.inputs["Scale"].default_value = (0.25, 6.0, 1.0)            # UV: x = metres along, y = across
        C.link(m, tc.outputs["UV"], mp.inputs["Vector"])
        wv = C.node(m, "ShaderNodeTexWave", (-520, 0), wave_type="BANDS", bands_direction="Y")
        wv.inputs["Scale"].default_value = 3.0
        wv.inputs["Distortion"].default_value = 9.0
        wv.inputs["Detail"].default_value = 4.0
        wv.inputs["Detail Scale"].default_value = 2.0
        C.link(m, mp.outputs[0], wv.inputs["Vector"])
        light = tuple(float(x) for x in rng.choice([[0.62, 0.36, 0.16], [0.75, 0.52, 0.28], [0.45, 0.22, 0.1]]))
        if kind == "driftwood":
            light = (0.56, 0.5, 0.42)
        dark = tuple(c * 0.55 for c in light)
        cr = C.ramp(m, [(0.0, light), (0.45, dark), (0.6, light), (1.0, tuple(c * 0.8 for c in light))], (-300, 0))
        C.link(m, wv.outputs["Fac"], cr.inputs[0])
        C.link(m, cr.outputs[0], C.bsdf(m).inputs["Base Color"])
        bump = C.node(m, "ShaderNodeBump", (-200, -250))
        bump.inputs["Strength"].default_value = 0.08
        C.link(m, wv.outputs["Fac"], bump.inputs["Height"])
        C.link(m, bump.outputs[0], C.bsdf(m).inputs["Normal"])
        return m
    if kind == "neon":
        return C.mat("TrackNeon", (0.015, 0.015, 0.025), metallic=0.6, rough=0.18, coat=1.0)
    if kind == "glass":
        return C.mat("TrackGlass", (0.85, 0.95, 1.0), rough=0.04, transmission=1.0, ior=1.45)
    if kind == "gold":
        return C.mat("TrackGold", (0.95, 0.62, 0.2), metallic=1.0, rough=0.16)
    if kind == "ice":
        return C.mat("TrackIce", (0.62, 0.86, 1.0), rough=0.1, transmission=0.55, ior=1.31, coat=0.6)
    if kind == "toy":
        return C.mat("TrackToy", (0.95, 0.62, 0.02), rough=0.28, coat=0.7)
    if kind == "white":
        return C.mat("TrackWhite", (0.82, 0.84, 0.88), metallic=0.2, rough=0.3, coat=0.4)
    if kind == "chrome":
        return C.mat("TrackChrome", (0.95, 0.95, 0.97), metallic=1.0, rough=0.08)
    if kind in ("stone", "basalt"):
        m = C.mat("TrackStone", (0.75, 0.55, 0.38), rough=0.75)
        nz = C.node(m, "ShaderNodeTexNoise", (-500, 0))
        nz.inputs["Scale"].default_value = 18.0
        nz.inputs["Detail"].default_value = 8.0
        cr = C.ramp(m, [(0.3, (0.3, 0.12, 0.05)), (0.7, (0.6, 0.32, 0.15))] if kind == "stone" else
                    [(0.3, (0.1, 0.1, 0.11)), (0.7, (0.26, 0.25, 0.26))], (-300, 0))
        C.link(m, nz.outputs["Fac"], cr.inputs[0])
        C.link(m, cr.outputs[0], C.bsdf(m).inputs["Base Color"])
        bump = C.node(m, "ShaderNodeBump", (-200, -250))
        bump.inputs["Strength"].default_value = 0.25
        C.link(m, nz.outputs["Fac"], bump.inputs["Height"])
        C.link(m, bump.outputs[0], C.bsdf(m).inputs["Normal"])
        return m
    # candy: rainbow along the track (vertex attribute "hue")
    m = C.mat("TrackCandy", (1, 1, 1), rough=0.25, coat=0.6)
    at = C.node(m, "ShaderNodeAttribute", (-600, 0), attribute_name="hue")
    cr = C.ramp(m, [(0.0, (0.95, 0.1, 0.28)), (0.25, (1.0, 0.5, 0.04)), (0.5, (0.06, 0.65, 0.32)),
                    (0.75, (0.06, 0.25, 0.9)), (1.0, (0.5, 0.12, 0.85))], (-350, 0))
    C.link(m, at.outputs["Fac"], cr.inputs[0])
    C.link(m, cr.outputs[0], C.bsdf(m).inputs["Base Color"])
    return m


def marble_material(name, kind, col, rng):
    if kind == "glass" and bpy.context.scene.render.engine != "CYCLES":
        kind = "glossy"
    if kind == "glass":
        m = C.mat(f"M_{name}", col, rough=0.0, transmission=1.0, ior=1.5)
        # coloured core seen through the glass
        return m
    if kind == "metal":
        return C.mat(f"M_{name}", col, metallic=0.5, rough=0.2, coat=0.5)
    m = C.mat(f"M_{name}", col, rough=0.16, coat=0.45, spec=0.4)        # glossy, but its own colour always wins
    if kind == "swirl":                                         # cat's-eye swirl -> you can see it roll
        tc = C.node(m, "ShaderNodeTexCoord", (-900, 0))
        wv = C.node(m, "ShaderNodeTexWave", (-700, 0))
        wv.inputs["Scale"].default_value = float(rng.uniform(1.2, 2.2))
        wv.inputs["Distortion"].default_value = float(rng.uniform(4, 9))
        wv.inputs["Detail"].default_value = 2.0
        C.link(m, tc.outputs["Object"], wv.inputs["Vector"])
        light = tuple(min(1.0, 0.12 + c * 0.9) for c in col)
        cr = C.ramp(m, [(0.6, col), (0.82, light), (0.94, (0.95, 0.95, 0.95))], (-450, 0))     # thin white swirl
        C.link(m, wv.outputs["Fac"], cr.inputs[0])
        C.link(m, cr.outputs[0], C.bsdf(m).inputs["Base Color"])
    return m


# ---------------------------------------------------------------- environment
def environment(env, rng, ground_z, center, accent, hue=None):
    sc = bpy.context.scene
    if env == "garden":
        el, az = float(rng.uniform(20, 45)), float(rng.uniform(0, 360))
        C.world_sky(sun_elev=el, sun_rot=az, strength=0.2)
        C.sun(3.4, elev=el, azim=az + 90, angle=2.0)
        gm = C.mat("Grass", (0.12, 0.3, 0.06), rough=0.9)
        nz = C.node(gm, "ShaderNodeTexNoise", (-500, 0))
        C.link(gm, C.node(gm, "ShaderNodeTexCoord", (-750, 0)).outputs["Object"], nz.inputs["Vector"])
        nz.inputs["Scale"].default_value = 1.6                   # metres: visible patches + fine blades
        nz.inputs["Detail"].default_value = 12.0
        cr = C.ramp(gm, [(0.35, (0.07, 0.2, 0.03)), (0.65, (0.22, 0.42, 0.08))], (-300, 0))
        C.link(gm, nz.outputs["Fac"], cr.inputs[0])
        C.link(gm, cr.outputs[0], C.bsdf(gm).inputs["Base Color"])
    elif env == "desert":
        C.world_sky(sun_elev=float(rng.uniform(18, 30)), sun_rot=float(rng.uniform(0, 360)), strength=0.22, dust=1.0)
        C.sun(4.0, elev=32, azim=float(rng.uniform(0, 360)), color=(1.0, 0.75, 0.5), angle=1.0)
        gm = C.mat("Sand", (0.62, 0.27, 0.09), rough=0.95)
        nz = C.node(gm, "ShaderNodeTexWave", (-500, 0))
        nz.inputs["Scale"].default_value = 0.6
        nz.inputs["Distortion"].default_value = 3.0
        bump = C.node(gm, "ShaderNodeBump", (-250, -200))
        bump.inputs["Strength"].default_value = 0.3
        C.link(gm, nz.outputs["Fac"], bump.inputs["Height"])
        C.link(gm, bump.outputs[0], C.bsdf(gm).inputs["Normal"])
    elif env == "neon":
        C.world_gradient((0.01, 0.0, 0.03), (0.0, 0.0, 0.0), 1.0)
        gm = C.mat("NeonFloor", (0.01, 0.01, 0.015), metallic=0.3, rough=0.12)
        tc = C.node(gm, "ShaderNodeTexCoord", (-900, 0))
        br = C.node(gm, "ShaderNodeTexBrick", (-650, 0))
        br.inputs["Scale"].default_value = 0.7
        br.inputs["Mortar Size"].default_value = 0.012
        br.inputs["Color1"].default_value = (0, 0, 0, 1)
        br.inputs["Color2"].default_value = (0, 0, 0, 1)
        br.inputs["Mortar"].default_value = (*accent, 1)
        C.link(gm, tc.outputs["Object"], br.inputs["Vector"])
        C.link(gm, br.outputs["Color"], C.bsdf(gm).inputs["Emission Color"])
        C.bsdf(gm).inputs["Emission Strength"].default_value = 0.35
        for k in range(4):
            a = k * math.pi / 2 + rng.uniform(0, 1)
            col = accent if k % 2 else C.hsv(rng.random(), 0.8, 1.0)
            C.area((center[0] + 14 * math.cos(a), center[1] + 14 * math.sin(a), center[2] + 6), center, 1800, 6, col)
    elif env == "studio":                                     # coloured studio backdrop: contrast for chrome + glass
        h = float(hue if hue is not None else rng.choice([0.6, 0.54, 0.72]))
        C.world_gradient(C.hsv(h, 0.35, 0.8), C.hsv(h, 0.7, 0.16), 0.9)       # soft tint: marbles keep their colour
        gm = C.mat("Studio", C.hsv(h, 0.72, 0.2), rough=0.45)
        C.area((center[0] + 10, center[1] - 8, center[2] + 14), center, 4000, 10, (1, 0.97, 0.94))
        C.area((center[0] - 12, center[1] + 6, center[2] + 8), center, 1800, 8, C.hsv(h + 0.5, 0.25, 1.0))
    elif env == "pastel":                                     # candy colours, deep enough for the marbles to pop
        h = float(rng.choice([0.92, 0.48, 0.58, 0.76]))
        C.world_gradient(C.hsv(h, 0.6, 0.6), C.hsv(h, 0.8, 0.2), 0.9)
        gm = C.mat("Studio", C.hsv(h, 0.85, 0.4), rough=0.35)
        C.area((center[0] + 10, center[1] - 8, center[2] + 14), center, 2600, 8, (1, 0.97, 0.94))
        C.area((center[0] - 12, center[1] + 6, center[2] + 8), center, 900, 8, (0.9, 0.95, 1))
    elif env == "snow":
        C.world_gradient((0.25, 0.45, 0.8), (0.6, 0.75, 0.95), 0.7)
        C.sun(3.2, elev=28, azim=float(rng.uniform(0, 360)), color=(1.0, 0.93, 0.85), angle=2.0)
        gm = C.mat("Snow", (0.55, 0.68, 0.85), rough=0.8)
        nz = C.node(gm, "ShaderNodeTexNoise", (-500, 0))
        nz.inputs["Scale"].default_value = 0.8
        nz.inputs["Detail"].default_value = 8.0
        C.link(gm, C.node(gm, "ShaderNodeTexCoord", (-750, 0)).outputs["Object"], nz.inputs["Vector"])
        bump = C.node(gm, "ShaderNodeBump", (-250, -200))
        bump.inputs["Strength"].default_value = 0.6
        C.link(gm, nz.outputs["Fac"], bump.inputs["Height"])
        C.link(gm, bump.outputs[0], C.bsdf(gm).inputs["Normal"])
    elif env == "lava":
        C.world_gradient((0.22, 0.16, 0.17), (0.4, 0.14, 0.06), 1.0)
        gm = C.mat("LavaRock", (0.025, 0.02, 0.02), rough=0.8)
        vo = C.node(gm, "ShaderNodeTexVoronoi", (-600, 0), feature="DISTANCE_TO_EDGE")
        vo.inputs["Scale"].default_value = 0.55
        C.link(gm, C.node(gm, "ShaderNodeTexCoord", (-850, 0)).outputs["Object"], vo.inputs["Vector"])
        cr = C.ramp(gm, [(0.0, (1.0, 0.35, 0.03)), (0.05, (0.8, 0.08, 0.0)), (0.1, (0, 0, 0))], (-350, 0))
        C.link(gm, vo.outputs["Distance"], cr.inputs[0])
        C.link(gm, cr.outputs[0], C.bsdf(gm).inputs["Emission Color"])
        C.bsdf(gm).inputs["Emission Strength"].default_value = 3.0
        C.area((center[0] + 9, center[1] - 7, center[2] + 13), center, 9500, 10, (1, 0.95, 0.9))
        C.area((center[0] - 11, center[1] + 7, center[2] + 7), center, 4500, 9, (1, 0.72, 0.5))
    elif env == "moon":
        C.world_gradient((0.004, 0.005, 0.012), (0.03, 0.035, 0.06), 1.0)
        C.sun(4.2, elev=34, azim=float(rng.uniform(0, 360)), color=(1.0, 0.97, 0.92), angle=0.6)
        C.area((center[0] - 11, center[1] + 7, center[2] + 9), center, 1500, 9, (0.55, 0.7, 1.0))
        gm = C.mat("MoonDust", (0.2, 0.2, 0.21), rough=0.95)
        nz = C.node(gm, "ShaderNodeTexNoise", (-500, 0))
        nz.inputs["Scale"].default_value = 0.5
        nz.inputs["Detail"].default_value = 12.0
        C.link(gm, C.node(gm, "ShaderNodeTexCoord", (-750, 0)).outputs["Object"], nz.inputs["Vector"])
        bump = C.node(gm, "ShaderNodeBump", (-250, -200))
        bump.inputs["Strength"].default_value = 1.0
        C.link(gm, nz.outputs["Fac"], bump.inputs["Height"])
        C.link(gm, bump.outputs[0], C.bsdf(gm).inputs["Normal"])
    elif env == "ocean":
        C.world_gradient((0.12, 0.35, 0.75), (0.75, 0.82, 0.9), 0.8)
        C.sun(4.0, elev=40, azim=float(rng.uniform(0, 360)), color=(1.0, 0.95, 0.86), angle=1.5)
        gm = C.mat("Water", (0.005, 0.12, 0.2), rough=0.08)
        nz = C.node(gm, "ShaderNodeTexNoise", (-500, 0))
        nz.inputs["Scale"].default_value = 1.1
        nz.inputs["Detail"].default_value = 5.0
        C.link(gm, C.node(gm, "ShaderNodeTexCoord", (-750, 0)).outputs["Object"], nz.inputs["Vector"])
        bump = C.node(gm, "ShaderNodeBump", (-250, -200))
        bump.inputs["Strength"].default_value = 0.45
        C.link(gm, nz.outputs["Fac"], bump.inputs["Height"])
        C.link(gm, bump.outputs[0], C.bsdf(gm).inputs["Normal"])
    else:                                                     # dark studio with spot lights
        C.world_gradient((0.16, 0.17, 0.21), (0.02, 0.02, 0.03), 1.0)
        gm = C.mat("DarkFloor", (0.05, 0.05, 0.06), metallic=0.0, rough=0.3)
        C.area((center[0] + 8, center[1] - 6, center[2] + 12), center, 7000, 8, (1, 0.95, 0.9))
        C.area((center[0] - 10, center[1] + 8, center[2] + 6), center, 3500, 8, accent)
        C.area((center[0], center[1], center[2] + 16), center, 5000, 14, (0.9, 0.93, 1.0))
        strip = C.emission_mat("Softbox", (1.0, 0.98, 0.95), 4.0)          # long softboxes: bright lines in chrome
        for k in range(5):
            a = k * 2 * math.pi / 5 + rng.uniform(0, 0.5)
            cx, cy = center[0] + 22 * math.cos(a), center[1] + 22 * math.sin(a)
            ob = C.mesh_obj(f"Softbox{k}", [(-0.6, 0, 0), (0.6, 0, 0), (0.6, 0, 14), (-0.6, 0, 14)], [(0, 1, 2, 3)], strip)
            ob.location = (cx, cy, ground_z)
            ob.rotation_euler = (0, 0, a + math.pi / 2)
    size = 400
    g = C.mesh_obj("Ground", [(-size, -size, 0), (size, -size, 0), (size, size, 0), (-size, size, 0)], [(0, 1, 2, 3)], gm)
    g.location = (center[0], center[1], ground_z)
    return g


# ---------------------------------------------------------------- track geometry
def sweep(track, profile, closed, s0=0.0, s1=None, step=2, name="Sweep", material=None, hue=False):
    """profile: list of (side, up) offsets in the channel frame. Returns object."""
    i0 = int(s0 / track.ds)
    i1 = int((s1 if s1 is not None else track.L) / track.ds)
    idx = np.arange(i0, max(i0 + 2, i1), step)
    P, U, S = track.P[idx], track.U[idx], track.S[idx]
    pr = np.asarray(profile, float)
    V = P[:, None, :] + S[:, None, :] * pr[None, :, 0:1] + U[:, None, :] * pr[None, :, 1:2]
    rows, cols = V.shape[:2]
    faces = C.grid_faces(rows, cols, closed)
    ob = C.mesh_obj(name, V.reshape(-1, 3), faces, material)
    # UVs: u = metres along the track, v = position around the profile (0..1)
    ss = track.s[idx]
    seglen = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pr, axis=0), axis=1))]
    vv = seglen / max(seglen[-1], 1e-6)
    uvs = []
    for f in faces:
        for vi in f:
            r_, c_ = divmod(vi, cols)
            uvs += [ss[r_], vv[c_]]
    ob.data.uv_layers.new(name="UVMap").data.foreach_set("uv", uvs)
    if hue:
        me = ob.data
        at = me.attributes.new("hue", "FLOAT", "POINT")
        h = np.repeat((track.s[idx] / track.L * 3.0) % 1.0, cols)
        at.data.foreach_set("value", h)
    return ob


def channel_profile(Rc, th, edge_deg=96, n=22):
    e = math.radians(edge_deg)
    inner = [(Rc * math.sin(a), -Rc * math.cos(a)) for a in np.linspace(-e, e, n)]
    outer = [((Rc + th) * math.sin(a), -(Rc + th) * math.cos(a)) for a in np.linspace(e, -e, n)]
    return inner + outer


def build_track(track, theme, rng, accent):
    Rc, th = track.Rc, 0.03
    tm = track_material(theme["track"], rng, accent)
    sweep(track, channel_profile(Rc, th), True, name="Track", material=tm, hue=theme["track"] == "candy")
    # rails along both lips
    e = math.radians(96)
    rail_mat = (C.emission_mat("Rail", accent, 1.1) if theme["track"] == "neon" else
                C.mat("Rail", (0.9, 0.9, 0.92), metallic=1.0, rough=0.15))
    circ = [(0.018 * math.cos(a), 0.018 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 10, endpoint=False)]
    for sg in (-1, 1):
        cx, cy = sg * (Rc + th / 2) * math.sin(e), -(Rc + th / 2) * math.cos(e)
        sweep(track, [(cx + a, cy + b) for a, b in circ], True, name="Rail", material=rail_mat)
    return tm


def supports(track, ground_z, rng, material):
    pts = track.P
    out = []
    mesh = None
    for s in np.arange(3.0, track.L - 3, 2.6):
        i = int(s / track.ds)
        top = pts[i] - track.U[i] * (track.Rc + 0.05)
        if top[2] - ground_z < 0.4 or track.U[i][2] < 0.7:
            continue
        # skip if another part of the track is right below
        d = np.hypot(pts[:, 0] - top[0], pts[:, 1] - top[1])
        below = (d < 0.55) & (pts[:, 2] < top[2] - 0.2) & (np.abs(track.s - s) > 2.0)
        if below.any():
            continue
        h = top[2] - ground_z
        if mesh is None:
            ob = C.cylinder("Post", 0.045, 1.0, material, 16)
            mesh = ob.data
            bpy.context.scene.collection.objects.unlink(ob)
        C.instance("Post", mesh, (top[0], top[1], ground_z + h / 2), scale=(1, 1, h))
        out.append(s)
    return out


def boosters(track, accent):
    m = C.emission_mat("Booster", accent, 3.0)
    tor = C.torus_mesh("BoostRing", track.Rc + 0.07, 0.018, m)
    for b0, b1, _ in track.boosters:
        for s in np.arange(b0 + 0.2, b1, 0.45):
            P, T, U, S, K = track.frame_at(s)
            C.instance("Boost", tor, P, rot=Vector(T).to_track_quat("Z", "Y"))


def pegs(track, race, material):
    if race.peg_pos is None:
        return
    me = C.cylinder("Peg", race.peg_r, 0.16, material, 20).data
    bpy.data.objects.remove(bpy.data.objects["Peg"])
    for k, (s, a) in enumerate(track.pegs):
        P, T, U, S, K = track.frame_at(s)
        C.instance("Peg", me, race.peg_pos[k], rot=Vector(U).to_track_quat("Z", "Y"))


def tunnels(track, rng, accent, theme):
    feats = [f for f in track.features if f["kind"] == "bridge" and f["s1"] - f["s0"] > 4]
    rng.shuffle(feats)
    glass = theme["track"] in ("glass", "chrome")
    m = (C.mat("Tube", (0.9, 0.97, 1.0), rough=0.03, transmission=1.0, ior=1.3) if glass else
         C.mat("Tunnel", (0.08, 0.08, 0.1), metallic=0.4, rough=0.35))
    ring_m = C.emission_mat("TunnelLight", accent, 8.0)
    out = []
    for f in feats[:2]:
        R = track.Rc + 0.22
        circ = [(R * math.cos(a), 0.05 + R * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 28, endpoint=False)]
        circ += [((R + 0.04) * math.cos(a), 0.05 + (R + 0.04) * math.sin(a))
                 for a in np.linspace(2 * math.pi, 0, 28, endpoint=False)]
        sweep(track, circ[:28], True, f["s0"] + 0.5, f["s1"] - 0.5, name="Tunnel", material=m)
        if not glass:
            tor = C.torus_mesh("TRing", R - 0.01, 0.012, ring_m)
            for s in np.arange(f["s0"] + 0.8, f["s1"] - 0.5, 0.9):
                P, T, U, S, K = track.frame_at(s)
                C.instance("TRing", tor, P + U * 0.05, rot=Vector(T).to_track_quat("Z", "Y"))
        out.append((f["s0"], f["s1"]))
    return out


def finish_arch(track, accent):
    P, T, U, S, K = track.frame_at(track.finish_s)
    post = C.mat("Post", (0.9, 0.9, 0.92), metallic=1.0, rough=0.2)
    w = track.Rc + 0.35
    for sg in (-1, 1):
        ob = C.cylinder("ArchPost", 0.035, 1.1, post, 16)
        ob.location = Vector(P + S * sg * w + U * 0.4)
        ob.rotation_mode = "QUATERNION"
        ob.rotation_quaternion = Vector(U).to_track_quat("Z", "Y")
    m = C.mat("Checker", (1, 1, 1), rough=0.5)
    tc = C.node(m, "ShaderNodeTexCoord", (-700, 0))
    ck = C.node(m, "ShaderNodeTexChecker", (-450, 0))
    ck.inputs["Scale"].default_value = 8.0
    ck.inputs["Color1"].default_value = (1, 1, 1, 1)
    ck.inputs["Color2"].default_value = (0.01, 0.01, 0.01, 1)
    C.link(m, tc.outputs["UV"], ck.inputs["Vector"])
    C.link(m, ck.outputs["Color"], C.bsdf(m).inputs["Base Color"])
    C.link(m, ck.outputs["Color"], C.bsdf(m).inputs["Emission Color"])
    C.bsdf(m).inputs["Emission Strength"].default_value = 0.6
    a = P + U * 0.95 - S * w
    b = P + U * 0.95 + S * w
    v = [a, b, b + U * 0.18, a + U * 0.18]
    ob = C.mesh_obj("Banner", v, [(0, 1, 2, 3)], m, smooth=False)
    me = ob.data
    uv = me.uv_layers.new()
    uv.data.foreach_set("uv", [0, 0, 6, 0, 6, 1, 0, 1])
    # checkered line on the track itself
    sweep(track, [(x, y + 0.004) for x, y in channel_profile(track.Rc - 0.004, 0.0, 90, 16)[:16]], False,
          track.finish_s - 0.06, track.finish_s + 0.06, 1, "FinishLine",
          C.emission_mat("FinishLine", (1, 1, 1), 3.0))


# ---------------------------------------------------------------- camera
SHOTS = ["follow", "follow", "side", "follow", "top", "pack", "follow", "side"]    # calm, readable race coverage


def unblock(cams, tgts, tgt_s, tr, ground_z):
    """camera never under the floor, inside the track, or looking through other track pieces: lift it until clear."""
    Pt_all, St_all = tr.P[::4], tr.s[::4]
    clear_r = tr.Rc + 0.09
    ts = np.linspace(0.0, 0.85, 14)[:, None]
    for f in range(len(cams)):
        c, g = cams[f].copy(), tgts[f]
        c[2] = max(c[2], ground_z + 0.35)
        Pt = Pt_all[np.abs(St_all - tgt_s[f]) > 4.0]
        for k in range(10):
            seg = c[None] + (g - c)[None] * ts
            d2 = ((seg[:, None, :] - Pt[None]) ** 2).sum(-1).min(1)
            if d2[0] > (tr.Rc + 0.45) ** 2 and d2[1:].min() > clear_r ** 2:    # camera itself keeps a real distance
                break
            c = c + np.array([0, 0, 0.35]) + (c - g) * 0.08
        cams[f] = c
    return cams


def over_rim(cam, x, P, U, S, Rc, clear=0.16):
    """a camera beside the channel must look over the near rim (+ rail) to see the marble inside: lift it along U
    until the sight line to the marble passes `clear` above the rim height."""
    v, m = cam - P, x - P
    ds, h = float(v @ S), float(v @ U)
    ms, mu = float(m @ S), float(m @ U)
    if abs(ds) <= Rc + 0.02 or abs(ds - ms) < 1e-3:
        return cam                                            # camera is above the channel itself
    rim = np.sign(ds) * (Rc + 0.03)
    need = mu + (clear - mu) * (ds - ms) / (rim - ms)
    return cam + U * (need - h) if h < need else cam


def plan_camera(sim, rng, fps, n_marb, shots=None, sides=None):
    tr = sim["track"]
    pos, svals, order = sim["pos"], sim["s"], sim["order"]
    N = sim["frames"]
    hold = sim["hold"]
    Z = np.array([0, 0, 1.0])
    in_loop = np.zeros(N, bool)
    loops = [(f["s0"] - 0.5, f["s1"] + 0.5) for f in tr.features if f["kind"] == "loop"]
    # the camera follows the front of the pack, not marble number one: the lead changes all the time
    w = np.exp((svals - svals.max(1, keepdims=True)) / 0.45)
    w /= w.sum(1, keepdims=True)
    foc = (svals * w).sum(1)
    g = np.exp(-0.5 * (np.arange(-fps, fps + 1) / (0.2 * fps)) ** 2)
    foc = np.convolve(np.pad(foc, fps, mode="edge"), g / g.sum(), "valid")
    cams, tgts = np.zeros((N, 3)), np.zeros((N, 3))
    lens, fst, tgt_s = np.zeros(N), np.zeros(N), np.zeros(N)
    cuts = []
    first_fin = int(np.nanmin(np.where(np.isfinite(sim["finish_t"]), sim["finish_t"], np.inf)) * fps)
    fresh = shots is None
    shots = [] if fresh else shots
    f = N
    if fresh:
        shots.append(("start", 0, hold + int(2.0 * fps)))
        f = shots[-1][2]
    while f < N:
        if f >= first_fin - int(2.5 * fps):
            shots.append(("finish", f, N))
            break
        k = str(rng.choice(SHOTS))
        if shots and k == shots[-1][0]:
            continue
        d = int(rng.uniform(5.0, 8.0) * fps)
        end = min(N, f + d, max(f + int(1.5 * fps), first_fin - int(2.5 * fps)))
        shots.append((k, f, end))
        f = end
    if sides is None:
        sides = [float(rng.choice([-1, 1])) for _ in shots]
    for (kind, a, b), side in zip(shots, sides):
        cuts.append(a)
        fixed = None
        for fr in range(a, b):
            s = float(foc[fr])
            P, T, U, S, K = tr.frame_at(s)
            x = P - U * sim["race"].rho
            lp = any(l0 < s < l1 for l0, l1 in loops)
            k = "side" if lp and kind in ("chase", "close", "top", "front", "pack", "follow") else kind
            if k == "start":
                P0, T0, U0, S0, _ = tr.frame_at(min(tr.L, svals[fr].max() + 1.6))
                cam = P0 + U0 * 0.8 + S0 * side * 0.3 + Z * 1.2
                tgt = pos[fr].mean(0)
                L_, F_ = 28, 11.0
            elif k == "follow":                                       # behind + above the leading group
                grp = x
                cam = grp - T * 1.35 + Z * 1.25 + U * 0.2            # high enough that chasers pass below
                tgt = grp + T * 0.45
                L_, F_ = 34, 16.0
            elif k == "inside":                                       # low, in the channel: nothing can get in between
                Pi, Ti, Ui, Si, _ = tr.frame_at(max(0.0, s - 1.0))
                cam = Pi + Ui * 0.22                              # rides the track's own centre line
                tgt = x + T * 0.15
                L_, F_ = 28, 16.0
            elif k == "chase":
                cam = x - T * 1.4 + U * 0.4 + Z * 1.3
                tgt = x + T * 0.7
                L_, F_ = 32, 11.0
            elif k == "side":
                Sh = np.cross(T, Z)
                Sh = Sh / (np.linalg.norm(Sh) + 1e-9)                # level sideways, also on banked track
                cam = x + Sh * side * 1.35 + Z * 1.15
                tgt = x + T * 0.1
                L_, F_ = 36, 11.0
            elif k == "front":
                P2, T2, U2, S2, _ = tr.frame_at(min(tr.L, s + 2.6))
                cam = P2 + U2 * 0.4 + S2 * side * 0.12 + Z * 0.1
                tgt = x
                L_, F_ = 70, 2.4
            elif k == "close":
                cam = x - T * 0.5 + S * side * 0.28 + U * 0.1
                tgt = x + T * 0.15
                L_, F_ = 60, 1.6
            elif k == "top":
                cam = x + Z * 2.6 - T * 0.5
                tgt = x
                L_, F_ = 36, 11.0
            elif k == "pack":
                grp = x - T * 0.3
                cam = grp - T * 1.4 + U * 0.5 + Z * 2.2               # high: the chasers roll by underneath
                tgt = grp
                L_, F_ = 32, 11.0
            elif k == "wide":
                if fixed is None:
                    Pw, Tw, Uw, Sw, _ = tr.frame_at(min(tr.L, s + 6.0))
                    fixed = Pw + Sw * side * 4.5 + Z * 2.5
                cam = fixed
                tgt = x
                L_, F_ = 40, 8.0
            else:                                                     # finish: fixed beside the finish line
                if fixed is None:
                    Pf, Tf, Uf, Sf, _ = tr.frame_at(min(tr.L, tr.finish_s + 1.2))
                    fixed = Pf + Sf * side * 2.2 + Uf * 0.6 + Z * 1.4       # beside + above: whole line in view
                cam = fixed
                Pt, *_ = tr.frame_at(tr.finish_s - 0.5)
                runners = [i for i in order[fr] if svals[fr, i] < tr.finish_s + 0.3]
                tgt = pos[fr, runners[0]] * 0.4 + Pt * 0.6 if runners else Pt
                L_, F_ = 34, 16.0
            if not lp and k not in ("top", "inside"):
                cam = over_rim(cam, x, P, U, S, tr.Rc)
            if not lp:                                                # always look DOWN at the marbles
                lift = {"side": 1.0, "follow": 1.2, "pack": 1.2, "chase": 0.8, "finish": 0.8, "start": 0.5}.get(k, 0.0)
                cam = cam.copy()
                cam[2] = max(cam[2], x[2] + lift)
            cams[fr], tgts[fr], lens[fr], fst[fr], tgt_s[fr] = cam, tgt, L_, F_, s
    return cams, tgts, lens, fst, cuts, shots, tgt_s, sides


FLAGS = {}                                                    # shot -> (first frame, step, hidden? per sample)


def _sight(sc, dg, c, x, r):
    """True when nothing but glass stands between camera c and marble centre x."""
    d = x - c
    dist = d.length - r * 1.3
    if dist <= 0:
        return True
    d.normalize()
    o = c
    for _ in range(4):
        hit, loc, nrm, idx, ob, mtx = sc.ray_cast(dg, o, d, distance=dist - (o - c).length)
        if not hit:
            return True
        mat = ob.active_material.name if ob and ob.active_material else ""
        if not mat.startswith("Tube"):
            return False
        o = loc + d * 0.01
    return True


def marble_tags(cps, tgs, lens, sim, r, step=2):
    """where every marble appears in the picture, per frame, for the name tags drawn on top later:
    [u*1000, v*1000 (0..1000 = inside, v from the bottom), visible, radius as 1/10000 of the long side]."""
    sc = bpy.context.scene
    dg = bpy.context.evaluated_depsgraph_get()
    pos = sim["pos"]
    N, n = pos.shape[0], pos.shape[1]
    W, H = sc.render.resolution_x, sc.render.resolution_y
    Zw = np.array([0, 0, 1.0])
    out, vis = [], np.ones(n, bool)
    for f in range(N):
        c, dv = cps[f], tgs[f] - cps[f]
        fw = dv / (np.linalg.norm(dv) + 1e-9)
        rt = np.cross(fw, Zw)
        rt = rt / np.linalg.norm(rt) if np.linalg.norm(rt) > 1e-4 else np.array([1.0, 0, 0])
        up = np.cross(rt, fw)
        rel = pos[f] - c
        z = rel @ fw
        zs = np.maximum(z, 1e-3)
        k = lens[f] / 36.0
        u = 0.5 + (rel @ rt) / zs * k * (1.0 if W >= H else H / W)
        v = 0.5 + (rel @ up) / zs * k * (W / H if W >= H else 1.0)
        rad = r / zs * k
        if f % step == 0:
            vis = np.array([z[i] > 0.05 and _sight(sc, dg, Vector(c), Vector(pos[f, i]), r) for i in range(n)])
        row = []
        for i in range(n):
            row += [int(u[i] * 1000), int(v[i] * 1000), int(bool(vis[i]) and z[i] > 0.05), int(rad[i] * 10000)]
        out.append(row)
    return out


def blocked_shots(cams, tgts, lens, sim, shots, r, step=3, limit=0.15):
    """real line-of-sight test against the built scene (track, posts, tunnels, ground; marbles not built yet):
    returns, per shot, the part of the frames where the leading marble is hidden or outside the picture."""
    sc = bpy.context.scene
    dg = bpy.context.evaluated_depsgraph_get()
    pos, order = sim["pos"], sim["order"]
    bad = []
    for i, (kind, a, b) in enumerate(shots):
        frames = range(a, b, step)
        hid, flags = 0, []
        for fr in frames:
            flags.append(hid)
            c, x = Vector(cams[fr]), Vector(pos[fr, order[fr][0]])
            d = x - c
            dist = d.length - r * 1.4
            if dist <= 0:
                continue
            half = math.atan(18.0 * 9 / 16 / lens[fr]) * 0.85      # narrow side of the picture, either format
            if d.angle(Vector(tgts[fr]) - c, 0.0) > half:
                hid += 1
                continue
            d.normalize()
            o = c
            for _ in range(4):                                # see through glass tubes
                hit, loc, nrm, idx, ob, mtx = sc.ray_cast(dg, o, d, distance=dist - (o - c).length)
                if not hit:
                    break
                mat = ob.active_material.name if ob and ob.active_material else ""
                if not mat.startswith("Tube"):
                    hid += 1
                    break
                o = loc + d * 0.01
        bad.append(hid / max(1, len(frames)))
        FLAGS[i] = (a, step, np.diff(np.array(flags + [hid])) > 0)
    return bad


# ---------------------------------------------------------------- build
def build(job):
    rng = np.random.default_rng(job["seed"])
    opts = job.get("opts", {})
    fps = int(job["fps"])
    sim = ms.load(job["sim"]) if job.get("sim") else ms.run(job["seed"], opts, fps)
    p = sim["params"]
    tname, n, names = p["theme"], p["n"], p["names"]
    theme = THEMES[tname]
    tr, race = sim["track"], sim["race"]
    neon = theme["track"] == "neon"
    accent = C.hsv(float(rng.choice([0.5, 0.56, 0.78, 0.86, 0.92, 0.38] if neon else
                                    [0.0, 0.08, 0.13, 0.5, 0.55, 0.62, 0.78, 0.88])), 0.97 if neon else 0.85, 1.0)
    ground_z = float(tr.P[:, 2].min() - 1.2)
    center = tr.P.mean(0)
    env = opts.get("background") if opts.get("background") in ("garden", "desert", "studio", "pastel", "dark", "neon",
                                                                  "snow", "lava", "moon", "ocean") else theme["env"]
    environment(env, rng, ground_z, center, accent, theme.get("hue"))
    light = float(opts.get("light") or 1.0)
    bpy.context.scene.view_settings.exposure = float(np.log2(max(0.2, light)))
    tm = build_track(tr, theme, rng, accent)
    post_m = C.mat("PostMat", (0.85, 0.85, 0.88), metallic=1.0, rough=0.25) if theme["track"] != "wood" else tm
    supports(tr, ground_z, rng, post_m)
    boosters(tr, accent)
    pegs(tr, race, C.mat("PegMat", (0.95, 0.8, 0.3), metallic=1.0, rough=0.15))
    tunnels(tr, rng, accent, theme)
    finish_arch(tr, accent)

    cam = C.make_camera(35)
    smooth = {"cinematic": 0.05, "tight": 0.22}.get(opts.get("camera"), 0.12)
    portrait = job.get("aspect") == "9:16"
    t_alpha = min(0.6, smooth * 3)

    def trial(shots, sides):
        cams, tgts, lens, fst, cuts, shots, tgt_s, sides = plan_camera(sim, rng, fps, n, shots, sides)
        low = np.zeros(len(cams), bool)
        for k, a, b in shots:
            low[a:b] = k == "inside"
        free = unblock(cams.copy(), tgts, tgt_s, tr, ground_z)
        cams = np.where(low[:, None], cams, free)
        if portrait:
            lens = lens * 0.62                                # same view width as 16:9
        # smoothing cuts corners: fine in the open, but the inside camera must stay exactly on the track
        cams = np.where(low[:, None], cams, C.smooth(cams, cuts, smooth))
        tgts = np.where(low[:, None], cams + C.smooth(tgts - cams, cuts, 0.35), C.smooth(tgts, cuts, t_alpha))
        frac = blocked_shots(cams, tgts, lens, sim, shots, race.r)
        return (cams, tgts, lens, fst, cuts, shots, tgt_s, sides), frac

    plan, frac = trial(None, None)
    shots, sides = list(plan[5]), list(plan[7])
    if max(frac) > 0.1:                                       # some shots look at a wall: try every camera type there
        best = [(f, shots[i][0], sides[i]) for i, f in enumerate(frac)]
        for kind, sd in (("follow", 1.0), ("side", 1.0), ("side", -1.0), ("top", 1.0), ("pack", 1.0),
                         ("chase", 1.0), ("inside", 1.0), ("finish", -1.0)):
            alt = [(kind if kind != "finish" or k == "finish" else k, a, b) for k, a, b in shots]
            _, fr2 = trial(alt, [sd if kind in ("side", "finish") else s for s in sides])
            for i, f in enumerate(fr2):
                if f + 0.05 < best[i][0] and (kind != "finish" or shots[i][0] == "finish"):
                    best[i] = (f, alt[i][0], sd if kind in ("side", "finish") else sides[i])
        shots = [(best[i][1], a, b) for i, (k, a, b) in enumerate(shots)]
        sides = [best[i][2] for i in range(len(shots))]
        plan, frac = trial(shots, sides)
    # blocked stretches left inside a shot: cut to the low camera inside the channel just for that moment
    ns, nd = [], []
    for i, (k, a, b) in enumerate(shots):
        f0, st, fl = FLAGS[i]
        hid = np.nonzero(fl)[0]
        if k == "inside" or not len(hid):
            ns.append((k, a, b))
            nd.append(sides[i])
            continue
        h0, h1 = max(a, f0 + hid[0] * st - 6), min(b, f0 + (hid[-1] + 1) * st + 6)
        need = int(1.4 * fps)
        if h1 - h0 < need:
            h0 = max(a, h1 - need)
            h1 = min(b, h0 + need)
        if h0 - a < need:
            h0 = a
        if b - h1 < need:
            h1 = b
        for kk, p0, p1 in ((k, a, h0), ("inside", h0, h1), (k, h1, b)):
            if p1 > p0:
                ns.append((kk, int(p0), int(p1)))
                nd.append(sides[i])
    if len(ns) != len(shots):
        shots, sides = ns, nd
        plan, frac = trial(shots, sides)
    cams, tgts, lens, fst, cuts, shots, tgt_s, sides = plan
    print(f"[studio3d] camera: {len(shots)} shots, worst {max(frac):.0%} hidden, "
          f"{[k for k, a, b in shots]}", flush=True)
    tags = marble_tags(cams, tgts, lens, sim, race.r)

    objs = []
    for i, nm in enumerate(names):
        col = tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in ms.COLORS[nm])    # = leaderboard dot
        kind = str(rng.choice(theme["marbles"]))
        mm = marble_material(nm, kind, col, rng)
        if neon:                                              # marbles glow softly in the dark
            C.bsdf(mm).inputs["Emission Color"].default_value = (*col, 1)
            C.bsdf(mm).inputs["Emission Strength"].default_value = 0.45
        ob = C.uv_sphere(f"Marble_{nm}", race.r, mm)
        ob.rotation_mode = "QUATERNION"
        C.bake(ob, "location", sim["pos"][:, i, :])
        C.bake(ob, "rotation_quaternion", sim["rot"][:, i, :])
        objs.append(ob)

    cpos, ctgt = C.bake_camera(cam, cams, tgts, lens, fst, cuts, dof=False, smoothed=True)

    sc = Scene()
    sc.frames = sim["frames"]
    fin = sim["finish_t"]
    sc.info = {
        "category": "marble", "theme": tname, "label": theme["label"], "fps": fps, "frames": sim["frames"],
        "names": names, "colors": [[int(c * 255) for c in ms.COLORS[nm]] for nm in names],
        "order": sim["order"].tolist(), "finish_t": [float(x) for x in fin],
        "winner": names[int(np.argmin(fin))], "hold": sim["hold"],
        "events": [[float(t), k, float(g), int(i), [float(v) for v in x]] for (t, k, g, i, x) in sim["events"]],
        "cam": np.asarray(cpos)[::2].round(3).tolist(), "cam_step": 2,
        "shots": [[k, a, b] for k, a, b in shots], "track_len": round(tr.L, 1), "marbles": n, "tags": tags,
    }
    sc.update = lambda f: None
    return sc
