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
    if kind == "wood":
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
    if kind == "chrome":
        return C.mat("TrackChrome", (0.95, 0.95, 0.97), metallic=1.0, rough=0.08)
    if kind == "stone":
        m = C.mat("TrackStone", (0.75, 0.55, 0.38), rough=0.75)
        nz = C.node(m, "ShaderNodeTexNoise", (-500, 0))
        nz.inputs["Scale"].default_value = 18.0
        nz.inputs["Detail"].default_value = 8.0
        cr = C.ramp(m, [(0.3, (0.55, 0.36, 0.22)), (0.7, (0.86, 0.66, 0.46))], (-300, 0))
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
    cr = C.ramp(m, [(0.0, (1.0, 0.45, 0.6)), (0.25, (1.0, 0.85, 0.4)), (0.5, (0.5, 0.95, 0.75)),
                    (0.75, (0.5, 0.7, 1.0)), (1.0, (0.85, 0.55, 1.0))], (-350, 0))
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
        return C.mat(f"M_{name}", tuple(0.35 + 0.65 * c for c in col), metallic=1.0, rough=0.12)
    m = C.mat(f"M_{name}", col, rough=0.08, coat=1.0)
    if kind == "swirl":                                         # cat's-eye swirl -> you can see it roll
        tc = C.node(m, "ShaderNodeTexCoord", (-900, 0))
        wv = C.node(m, "ShaderNodeTexWave", (-700, 0))
        wv.inputs["Scale"].default_value = float(rng.uniform(1.2, 2.2))
        wv.inputs["Distortion"].default_value = float(rng.uniform(4, 9))
        wv.inputs["Detail"].default_value = 2.0
        C.link(m, tc.outputs["Object"], wv.inputs["Vector"])
        light = tuple(min(1.0, 0.25 + c * 0.6 + 0.35) for c in col)
        cr = C.ramp(m, [(0.35, col), (0.6, light), (0.75, (1, 1, 1))], (-450, 0))
        C.link(m, wv.outputs["Fac"], cr.inputs[0])
        C.link(m, cr.outputs[0], C.bsdf(m).inputs["Base Color"])
    return m


# ---------------------------------------------------------------- environment
def environment(env, rng, ground_z, center, accent):
    sc = bpy.context.scene
    if env == "garden":
        el, az = float(rng.uniform(20, 45)), float(rng.uniform(0, 360))
        C.world_sky(sun_elev=el, sun_rot=az, strength=0.18)
        C.sun(4.5, elev=el, azim=az + 90, angle=2.0)
        gm = C.mat("Grass", (0.12, 0.3, 0.06), rough=0.9)
        nz = C.node(gm, "ShaderNodeTexNoise", (-500, 0))
        nz.inputs["Scale"].default_value = 3.0
        nz.inputs["Detail"].default_value = 10.0
        cr = C.ramp(gm, [(0.35, (0.07, 0.2, 0.03)), (0.65, (0.22, 0.42, 0.08))], (-300, 0))
        C.link(gm, nz.outputs["Fac"], cr.inputs[0])
        C.link(gm, cr.outputs[0], C.bsdf(gm).inputs["Base Color"])
    elif env == "desert":
        C.world_sky(sun_elev=float(rng.uniform(5, 12)), sun_rot=float(rng.uniform(0, 360)), strength=0.7, dust=3.0)
        C.sun(4.0, elev=9, azim=float(rng.uniform(0, 360)), color=(1.0, 0.75, 0.5), angle=1.0)
        gm = C.mat("Sand", (0.8, 0.6, 0.38), rough=0.95)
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
        br.inputs["Scale"].default_value = 2.5
        br.inputs["Mortar Size"].default_value = 0.006
        br.inputs["Color1"].default_value = (0, 0, 0, 1)
        br.inputs["Color2"].default_value = (0, 0, 0, 1)
        br.inputs["Mortar"].default_value = (*accent, 1)
        C.link(gm, tc.outputs["Object"], br.inputs["Vector"])
        C.link(gm, br.outputs["Color"], C.bsdf(gm).inputs["Emission Color"])
        C.bsdf(gm).inputs["Emission Strength"].default_value = 1.1
        for k in range(4):
            a = k * math.pi / 2 + rng.uniform(0, 1)
            col = accent if k % 2 else C.hsv(rng.random(), 0.8, 1.0)
            C.area((center[0] + 14 * math.cos(a), center[1] + 14 * math.sin(a), center[2] + 6), center, 1800, 6, col)
    elif env == "studio" or env == "pastel":
        top = (0.95, 0.95, 0.97) if env == "studio" else (1.0, 0.86, 0.92)
        C.world_gradient(top, tuple(c * 0.8 for c in top), 0.9)
        gm = C.mat("Studio", (0.85, 0.85, 0.87) if env == "studio" else (0.98, 0.8, 0.88), rough=0.35)
        C.area((center[0] + 10, center[1] - 8, center[2] + 14), center, 4000, 10, (1, 0.97, 0.94))
        C.area((center[0] - 12, center[1] + 6, center[2] + 8), center, 1800, 8, (0.9, 0.95, 1))
    else:                                                     # dark studio with spot lights
        C.world_gradient((0.03, 0.035, 0.05), (0.005, 0.005, 0.008), 1.0)
        gm = C.mat("DarkFloor", (0.02, 0.02, 0.025), metallic=0.0, rough=0.25)
        C.area((center[0] + 8, center[1] - 6, center[2] + 12), center, 3500, 5, (1, 0.95, 0.9))
        C.area((center[0] - 10, center[1] + 8, center[2] + 6), center, 1500, 6, accent)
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
    rail_mat = (C.emission_mat("Rail", accent, 6.0) if theme["track"] == "neon" else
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
    m = C.emission_mat("Booster", accent, 12.0)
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
SHOTS = ["chase", "side", "front", "close", "top", "wide", "pack", "chase", "side", "front"]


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


def plan_camera(sim, rng, fps, n_marb):
    tr = sim["track"]
    pos, svals, order = sim["pos"], sim["s"], sim["order"]
    N = sim["frames"]
    hold = sim["hold"]
    Z = np.array([0, 0, 1.0])
    in_loop = np.zeros(N, bool)
    loops = [(f["s0"] - 0.5, f["s1"] + 0.5) for f in tr.features if f["kind"] == "loop"]
    cams, tgts = np.zeros((N, 3)), np.zeros((N, 3))
    lens, fst, tgt_s = np.zeros(N), np.zeros(N), np.zeros(N)
    cuts = []
    first_fin = int(np.nanmin(np.where(np.isfinite(sim["finish_t"]), sim["finish_t"], np.inf)) * fps)
    shots = []
    f = 0
    shots.append(("start", 0, hold + int(2.0 * fps)))
    f = shots[-1][2]
    while f < N:
        if f >= first_fin - int(2.5 * fps):
            shots.append(("finish", f, N))
            break
        k = str(rng.choice(SHOTS))
        if shots and k == shots[-1][0]:
            continue
        d = int(rng.uniform(3.2, 5.5) * fps)
        end = min(N, f + d, max(f + int(1.5 * fps), first_fin - int(2.5 * fps)))
        shots.append((k, f, end))
        f = end
    for kind, a, b in shots:
        cuts.append(a)
        side = float(rng.choice([-1, 1]))
        fixed = None
        for fr in range(a, b):
            lead = order[fr][0]
            x = pos[fr, lead]
            s = svals[fr, lead]
            P, T, U, S, K = tr.frame_at(s)
            lp = any(l0 < s < l1 for l0, l1 in loops)
            k = "side" if lp and kind in ("chase", "close", "top", "front", "pack") else kind
            if k == "start":
                P0, T0, U0, S0, _ = tr.frame_at(min(tr.L, svals[fr].max() + 1.4))
                cam = P0 + U0 * 0.35 + S0 * side * 0.25 + Z * 0.15
                tgt = pos[fr].mean(0)
                L_, F_ = 45, 2.8
            elif k == "chase":
                cam = x - T * 1.4 + U * 0.5 + Z * 0.25
                tgt = x + T * 0.7
                L_, F_ = 32, 4.0
            elif k == "side":
                cam = x + S * side * 1.5 + U * 0.3 + Z * 0.2
                tgt = x + T * 0.3
                L_, F_ = 45, 3.2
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
                cam = x + Z * 3.2 + T * 0.4
                tgt = x
                L_, F_ = 35, 5.6
            elif k == "pack":
                grp = pos[fr, order[fr][:min(5, n_marb)]].mean(0)
                cam = grp - T * 2.2 + U * 0.8 + Z * 0.4
                tgt = grp
                L_, F_ = 38, 5.0
            elif k == "wide":
                if fixed is None:
                    Pw, Tw, Uw, Sw, _ = tr.frame_at(min(tr.L, s + 6.0))
                    fixed = Pw + Sw * side * 4.5 + Z * 2.5
                cam = fixed
                tgt = x
                L_, F_ = 40, 8.0
            else:                                                     # finish: fixed beside the finish line
                if fixed is None:
                    Pf, Tf, Uf, Sf, _ = tr.frame_at(min(tr.L, tr.finish_s + 1.8))
                    fixed = Pf + Sf * side * 0.9 + Uf * 0.45 + Z * 0.3
                cam = fixed
                Pt, *_ = tr.frame_at(tr.finish_s - 0.5)
                runners = [i for i in order[fr] if svals[fr, i] < tr.finish_s + 0.3]
                tgt = pos[fr, runners[0]] * 0.5 + Pt * 0.5 if runners else Pt
                L_, F_ = 40, 4.0
            cams[fr], tgts[fr], lens[fr], fst[fr], tgt_s[fr] = cam, tgt, L_, F_, s
    return cams, tgts, lens, fst, cuts, shots, tgt_s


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
    accent = C.hsv(float(rng.choice([0.0, 0.08, 0.13, 0.5, 0.55, 0.62, 0.78, 0.88])), 0.85, 1.0)
    ground_z = float(tr.P[:, 2].min() - 1.2)
    center = tr.P.mean(0)
    env = opts.get("background") if opts.get("background") in ("garden", "desert", "studio", "pastel", "dark", "neon") else theme["env"]
    environment(env, rng, ground_z, center, accent)
    light = float(opts.get("light") or 1.0)
    bpy.context.scene.view_settings.exposure = float(np.log2(max(0.2, light)))
    tm = build_track(tr, theme, rng, accent)
    post_m = C.mat("PostMat", (0.85, 0.85, 0.88), metallic=1.0, rough=0.25) if theme["track"] != "wood" else tm
    supports(tr, ground_z, rng, post_m)
    boosters(tr, accent)
    pegs(tr, race, C.mat("PegMat", (0.95, 0.8, 0.3), metallic=1.0, rough=0.15))
    tunnels(tr, rng, accent, theme)
    finish_arch(tr, accent)

    objs = []
    for i, nm in enumerate(names):
        col = ms.COLORS[nm]
        kind = str(rng.choice(theme["marbles"]))
        ob = C.uv_sphere(f"Marble_{nm}", race.r, marble_material(nm, kind, col, rng))
        ob.rotation_mode = "QUATERNION"
        C.bake(ob, "location", sim["pos"][:, i, :])
        C.bake(ob, "rotation_quaternion", sim["rot"][:, i, :])
        objs.append(ob)

    cam = C.make_camera(35)
    cams, tgts, lens, fst, cuts, shots, tgt_s = plan_camera(sim, rng, fps, n)
    cams = unblock(cams, tgts, tgt_s, tr, ground_z)
    smooth = {"cinematic": 0.05, "tight": 0.22}.get(opts.get("camera"), 0.12)
    cpos, ctgt = C.bake_camera(cam, cams, tgts, lens, fst, cuts, alpha=smooth)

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
        "shots": [[k, a, b] for k, a, b in shots], "track_len": round(tr.L, 1), "marbles": n,
    }
    sc.update = lambda f: None
    return sc
