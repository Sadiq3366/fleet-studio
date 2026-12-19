"""Space & Universe category (inside Blender): solar systems, planets, black holes, galaxies, nebulae, asteroid belts.

All parameters come from space_plan.params (job["scene"]): Blender only builds what the host decided.
Everything is procedural (no image files): planets, rings, accretion disks, starfields, nebula clouds.
"""
import math
import random

import bpy
import numpy as np
from mathutils import Vector, noise

import common as C


class Scene:
    pass


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


# ---------------------------------------------------------------- world: stars + faint nebula tint
def world_space(p, rng):
    w, nt, out = C.world_new()
    N = nt.nodes
    L = nt.links
    tc = N.new("ShaderNodeTexCoord")
    total = None
    for scale, size, gain, power in ((38.0, 0.035, 5.0 * p["stars"], 7.0), (95.0, 0.05, 1.6 * p["stars"], 4.0)):
        vo = N.new("ShaderNodeTexVoronoi")
        vo.inputs["Scale"].default_value = scale
        L.new(tc.outputs["Generated"], vo.inputs["Vector"])
        # point-like star: exp(-(d/size)^2)
        m1 = N.new("ShaderNodeMath")
        m1.operation = "DIVIDE"
        L.new(vo.outputs["Distance"], m1.inputs[0])
        m1.inputs[1].default_value = size
        m2 = N.new("ShaderNodeMath")
        m2.operation = "POWER"
        L.new(m1.outputs[0], m2.inputs[0])
        m2.inputs[1].default_value = 2.0
        m3 = N.new("ShaderNodeMath")
        m3.operation = "MULTIPLY"
        L.new(m2.outputs[0], m3.inputs[0])
        m3.inputs[1].default_value = -1.0
        m4 = N.new("ShaderNodeMath")
        m4.operation = "EXPONENT"
        L.new(m3.outputs[0], m4.inputs[0])
        # random brightness per star
        sep = N.new("ShaderNodeSeparateColor")
        L.new(vo.outputs["Color"], sep.inputs[0])
        pw = N.new("ShaderNodeMath")
        pw.operation = "POWER"
        L.new(sep.outputs[0], pw.inputs[0])
        pw.inputs[1].default_value = power
        mm = N.new("ShaderNodeMath")
        mm.operation = "MULTIPLY"
        L.new(m4.outputs[0], mm.inputs[0])
        L.new(pw.outputs[0], mm.inputs[1])
        g = N.new("ShaderNodeMath")
        g.operation = "MULTIPLY"
        L.new(mm.outputs[0], g.inputs[0])
        g.inputs[1].default_value = gain
        if total is None:
            total = g
        else:
            a = N.new("ShaderNodeMath")
            a.operation = "ADD"
            L.new(total.outputs[0], a.inputs[0])
            L.new(g.outputs[0], a.inputs[1])
            total = a
    # star colour: slight blue/orange tint per star
    tint = N.new("ShaderNodeValToRGB")
    els = tint.color_ramp.elements
    els[0].color = (1.0, 0.75, 0.55, 1)
    els[1].color = (0.7, 0.82, 1.0, 1)
    vo2 = N.new("ShaderNodeTexVoronoi")
    vo2.inputs["Scale"].default_value = 38.0
    L.new(tc.outputs["Generated"], vo2.inputs["Vector"])
    sep2 = N.new("ShaderNodeSeparateColor")
    L.new(vo2.outputs["Color"], sep2.inputs[0])
    L.new(sep2.outputs[1], tint.inputs[0])
    starcol = N.new("ShaderNodeMix")
    starcol.data_type = "RGBA"
    starcol.blend_type = "MULTIPLY"
    starcol.inputs[0].default_value = 1.0
    L.new(tint.outputs[0], starcol.inputs[6])
    # faint nebula tint in the background
    nz = N.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 1.6
    nz.inputs["Detail"].default_value = 5.0
    nz.inputs["Roughness"].default_value = 0.62
    L.new(tc.outputs["Generated"], nz.inputs["Vector"])
    cols = p["colors"]
    neb = C.ramp_nodes(nt, [(0.32, tuple(c * 0.006 for c in cols[1])), (0.48, tuple(c * 0.03 for c in cols[0])),
                            (0.6, tuple(c * 0.075 for c in cols[1])), (0.74, tuple(c * 0.13 for c in cols[2]))])
    L.new(nz.outputs["Fac"], neb.inputs[0])
    sc = N.new("ShaderNodeCombineColor")
    L.new(total.outputs[0], sc.inputs[0])
    L.new(total.outputs[0], sc.inputs[1])
    L.new(total.outputs[0], sc.inputs[2])
    L.new(sc.outputs[0], starcol.inputs[7])
    add = N.new("ShaderNodeMix")
    add.data_type = "RGBA"
    add.blend_type = "ADD"
    add.inputs[0].default_value = 1.0
    L.new(starcol.outputs[2], add.inputs[6])
    L.new(neb.outputs[0], add.inputs[7])
    bg = N.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = 1.0
    L.new(add.outputs[2], bg.inputs["Color"])
    L.new(bg.outputs[0], out.inputs["Surface"])
    return w


# ---------------------------------------------------------------- materials
GAS_PAL = [[(0.85, 0.7, 0.55), (0.6, 0.4, 0.25), (0.95, 0.9, 0.8), (0.72, 0.38, 0.2)],
           [(0.92, 0.84, 0.62), (0.8, 0.7, 0.5), (0.97, 0.93, 0.8), (0.7, 0.6, 0.42)],
           [(0.18, 0.32, 0.88), (0.4, 0.62, 1.0), (0.12, 0.18, 0.55), (0.75, 0.85, 1.0)],
           [(0.62, 0.3, 0.78), (0.95, 0.62, 0.72), (0.38, 0.18, 0.6), (0.9, 0.85, 0.95)],
           [(0.3, 0.78, 0.72), (0.65, 0.95, 0.88), (0.15, 0.45, 0.5), (0.9, 1.0, 0.95)]]


def _n(m, kind, **kw):
    return C.node(m, kind, (0, 0), **kw)


def _math(m, op, a, b=None, val=None):
    n = _n(m, "ShaderNodeMath")
    n.operation = op
    if hasattr(a, "default_value") or hasattr(a, "links"):
        C.link(m, a, n.inputs[0])
    else:
        n.inputs[0].default_value = a
    if b is not None:
        if hasattr(b, "links"):
            C.link(m, b, n.inputs[1])
        else:
            n.inputs[1].default_value = b
    return n.outputs[0]


def planet_material(kind, seed, name, time_val=None, size=1.6):
    r = random.Random(seed)
    m = C.mat(f"Planet_{name}", rough=0.85, spec=0.3)
    b = C.bsdf(m)
    mp = _n(m, "ShaderNodeMapping")                      # same amount of detail on a moon and on a giant
    mp.inputs["Scale"].default_value = (1.6 / size,) * 3
    mp.inputs["Location"].default_value = tuple(r.uniform(-20, 20) for _ in range(3))
    C.link(m, _n(m, "ShaderNodeTexCoord").outputs["Object"], mp.inputs["Vector"])
    vec = mp.outputs["Vector"]
    if kind == "gas":
        pal = r.choice(GAS_PAL)
        sep = _n(m, "ShaderNodeSeparateXYZ")
        C.link(m, vec, sep.inputs[0])
        nz = _n(m, "ShaderNodeTexNoise", noise_dimensions="4D")
        nz.inputs["Scale"].default_value = r.uniform(1.8, 3.2)
        nz.inputs["Detail"].default_value = 8.0
        nz.inputs["Roughness"].default_value = 0.6
        nz.inputs["W"].default_value = r.uniform(0, 50)
        if time_val is not None:
            C.link(m, time_val, nz.inputs["W"])
        C.link(m, vec, nz.inputs["Vector"])
        z = _math(m, "MULTIPLY", sep.outputs["Z"], r.uniform(5, 11))
        warp = _math(m, "MULTIPLY", nz.outputs["Fac"], r.uniform(1.8, 3.2))
        s = _math(m, "SINE", _math(m, "ADD", z, warp))
        band = _math(m, "MULTIPLY_ADD", s, 0.5)
        band.node.inputs[2].default_value = 0.5
        cr = C.ramp(m, [(0.0, pal[0]), (0.3, pal[1]), (0.55, pal[2]), (0.8, pal[3]), (1.0, pal[0])])
        C.link(m, band, cr.inputs[0])
        C.link(m, cr.outputs[0], b.inputs["Base Color"])
        b.inputs["Roughness"].default_value = 0.6
        return m, pal[2]
    if kind in ("rocky", "lava", "ice"):
        nz = _n(m, "ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = r.uniform(2.5, 4.5)
        nz.inputs["Detail"].default_value = 12.0
        nz.inputs["Roughness"].default_value = 0.62
        C.link(m, vec, nz.inputs["Vector"])
        vo = _n(m, "ShaderNodeTexVoronoi")
        vo.inputs["Scale"].default_value = r.uniform(5, 9)
        C.link(m, vec, vo.inputs["Vector"])
        crater = C.ramp(m, [(0.0, (0, 0, 0)), (0.25, (1, 1, 1)), (0.32, (0.6, 0.6, 0.6)), (1.0, (0.55, 0.55, 0.55))])
        C.link(m, vo.outputs["Distance"], crater.inputs[0])
        bump = _n(m, "ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.45
        bump.inputs["Distance"].default_value = 0.03 * size
        h = _n(m, "ShaderNodeMix")
        h.data_type = "FLOAT"
        h.inputs[0].default_value = 0.5
        C.link(m, nz.outputs["Fac"], h.inputs[2])
        sepc = _n(m, "ShaderNodeSeparateColor")
        C.link(m, crater.outputs[0], sepc.inputs[0])
        C.link(m, sepc.outputs[0], h.inputs[3])
        C.link(m, h.outputs[0], bump.inputs["Height"])
        C.link(m, bump.outputs[0], b.inputs["Normal"])
        if kind == "rocky":
            pal = r.choice([[(0.35, 0.3, 0.27), (0.62, 0.55, 0.48)], [(0.45, 0.22, 0.12), (0.8, 0.5, 0.3)],
                            [(0.3, 0.3, 0.32), (0.7, 0.68, 0.66)]])
        elif kind == "ice":
            pal = [(0.55, 0.7, 0.85), (0.95, 0.97, 1.0)]
            b.inputs["Roughness"].default_value = 0.35
        else:
            pal = [(0.06, 0.04, 0.035), (0.22, 0.14, 0.1)]
        cr = C.ramp(m, [(0.3, pal[0]), (0.7, pal[1])])
        C.link(m, nz.outputs["Fac"], cr.inputs[0])
        C.link(m, cr.outputs[0], b.inputs["Base Color"])
        if kind in ("lava", "ice"):
            ed = _n(m, "ShaderNodeTexVoronoi", feature="DISTANCE_TO_EDGE")
            ed.inputs["Scale"].default_value = r.uniform(1.1, 1.9)
            wn = _n(m, "ShaderNodeTexNoise")                 # ragged, natural cracks instead of straight cells
            wn.inputs["Scale"].default_value = 2.2
            wn.inputs["Detail"].default_value = 8.0
            C.link(m, vec, wn.inputs["Vector"])
            wm = _n(m, "ShaderNodeMix", data_type="RGBA", blend_type="LINEAR_LIGHT")
            wm.inputs[0].default_value = 0.35
            C.link(m, vec, wm.inputs[6])
            C.link(m, wn.outputs["Color"], wm.inputs[7])
            C.link(m, wm.outputs[2], ed.inputs["Vector"])
            crack = C.ramp(m, [(0.0, (1, 1, 1)), (0.03, (0.35, 0.35, 0.35)), (0.12, (0, 0, 0))])
            C.link(m, ed.outputs["Distance"], crack.inputs[0])
            if kind == "lava":
                C.link(m, crack.outputs[0], b.inputs["Emission Strength"])
                b.inputs["Emission Color"].default_value = (1.0, 0.2, 0.015, 1)
                em = _n(m, "ShaderNodeMath")
                em.operation = "MULTIPLY"
                C.link(m, crack.outputs[0], em.inputs[0])
                em.inputs[1].default_value = 5.0
                C.link(m, em.outputs[0], b.inputs["Emission Strength"])
                return m, (1.0, 0.4, 0.1)
            mix = _n(m, "ShaderNodeMix")
            mix.data_type = "RGBA"
            C.link(m, crack.outputs[0], mix.inputs[0])
            C.link(m, cr.outputs[0], mix.inputs[6])
            mix.inputs[7].default_value = (0.15, 0.35, 0.6, 1)
            C.link(m, mix.outputs[2], b.inputs["Base Color"])
            return m, (0.7, 0.85, 1.0)
        return m, (0.8, 0.75, 0.7)
    # ocean world
    nz = _n(m, "ShaderNodeTexNoise", noise_dimensions="4D")
    nz.inputs["Scale"].default_value = r.uniform(1.6, 2.6)
    nz.inputs["Detail"].default_value = 12.0
    nz.inputs["Roughness"].default_value = 0.6
    nz.inputs["W"].default_value = r.uniform(0, 10)
    C.link(m, vec, nz.inputs["Vector"])
    land = C.ramp(m, [(0.5, (0.02, 0.08, 0.3)), (0.52, (0.03, 0.18, 0.35)), (0.535, (0.6, 0.55, 0.35)),
                      (0.58, (0.13, 0.3, 0.08)), (0.7, (0.35, 0.3, 0.15)), (0.8, (0.9, 0.9, 0.92))])
    C.link(m, nz.outputs["Fac"], land.inputs[0])
    C.link(m, land.outputs[0], b.inputs["Base Color"])
    rough = C.ramp(m, [(0.52, (0.12, 0.12, 0.12)), (0.54, (0.85, 0.85, 0.85))])
    C.link(m, nz.outputs["Fac"], rough.inputs[0])
    C.link(m, rough.outputs[0], b.inputs["Roughness"])
    return m, (0.4, 0.65, 1.0)


def cloud_material(seed, time_val=None, size=1.6):
    r = random.Random(seed + 1)
    m = bpy.data.materials.new("Clouds")
    C.sa(m, "use_nodes", True)
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.noise_dimensions = "4D"
    nz.inputs["Scale"].default_value = r.uniform(2.5, 4) * 1.6 / size
    nz.inputs["Detail"].default_value = 10.0
    nz.inputs["Roughness"].default_value = 0.6
    nz.inputs["Distortion"].default_value = 0.4
    if time_val is not None:
        nt.links.new(time_val, nz.inputs["W"])
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    cr = nt.nodes.new("ShaderNodeValToRGB")
    cr.color_ramp.elements[0].position = 0.5
    cr.color_ramp.elements[1].position = 0.66
    nt.links.new(nz.outputs["Fac"], cr.inputs[0])
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(cr.outputs[0], sep.inputs[0])
    pb = nt.nodes.new("ShaderNodeBsdfPrincipled")
    pb.inputs["Base Color"].default_value = (1, 1, 1, 1)
    pb.inputs["Roughness"].default_value = 0.9
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(sep.outputs[0], mix.inputs[0])
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(pb.outputs[0], mix.inputs[2])
    o = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(mix.outputs[0], o.inputs["Surface"])
    C.sa(m, "surface_render_method", "BLENDED")
    return m


def glow_shell_material(name, color, strength, power=3.0):
    """atmosphere: bright at the rim, invisible facing the camera."""
    m = bpy.data.materials.new(name)
    C.sa(m, "use_nodes", True)
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.5
    pw = nt.nodes.new("ShaderNodeMath")
    pw.operation = "POWER"
    nt.links.new(lw.outputs["Facing"], pw.inputs[0])
    pw.inputs[1].default_value = power
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*color, 1)
    em.inputs["Strength"].default_value = strength
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    add = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(pw.outputs[0], add.inputs[0])
    nt.links.new(tr.outputs[0], add.inputs[1])
    nt.links.new(em.outputs[0], add.inputs[2])
    o = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(add.outputs[0], o.inputs["Surface"])
    C.sa(m, "surface_render_method", "BLENDED")
    return m


def ring_material(seed, base):
    r = random.Random(seed + 2)
    m = bpy.data.materials.new("Rings")
    C.sa(m, "use_nodes", True)
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    uv = nt.nodes.new("ShaderNodeUVMap")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(uv.outputs[0], sep.inputs[0])
    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    nt.links.new(sep.outputs["X"], mul.inputs[0])
    mul.inputs[1].default_value = r.uniform(25, 45)
    nt.links.new(mul.outputs[0], comb.inputs["X"])
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.noise_dimensions = "1D"
    nz.inputs["Scale"].default_value = 1.0
    nz.inputs["Detail"].default_value = 6.0
    nz.inputs["W"].default_value = r.uniform(0, 100)
    nt.links.new(mul.outputs[0], nz.inputs["W"])
    a = nt.nodes.new("ShaderNodeValToRGB")
    els = a.color_ramp.elements
    els[0].position, els[0].color = 0.35, (0, 0, 0, 1)
    els[1].position, els[1].color = 0.65, (1, 1, 1, 1)
    nt.links.new(nz.outputs["Fac"], a.inputs[0])
    edge = nt.nodes.new("ShaderNodeValToRGB")                 # fade inner/outer edges
    e = edge.color_ramp.elements
    e[0].position, e[0].color = 0.0, (0, 0, 0, 1)
    e[1].position, e[1].color = 0.08, (1, 1, 1, 1)
    e3 = e.new(0.9)
    e3.color = (1, 1, 1, 1)
    e4 = e.new(1.0)
    e4.color = (0, 0, 0, 1)
    nt.links.new(sep.outputs["X"], edge.inputs[0])
    sa_ = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(a.outputs[0], sa_.inputs[0])
    se = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(edge.outputs[0], se.inputs[0])
    alpha = nt.nodes.new("ShaderNodeMath")
    alpha.operation = "MULTIPLY"
    nt.links.new(sa_.outputs[0], alpha.inputs[0])
    nt.links.new(se.outputs[0], alpha.inputs[1])
    al2 = nt.nodes.new("ShaderNodeMath")
    al2.operation = "MULTIPLY"
    nt.links.new(alpha.outputs[0], al2.inputs[0])
    al2.inputs[1].default_value = 0.85
    pb = nt.nodes.new("ShaderNodeBsdfPrincipled")
    pb.inputs["Base Color"].default_value = (*base, 1)
    pb.inputs["Roughness"].default_value = 0.85
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(al2.outputs[0], mix.inputs[0])
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(pb.outputs[0], mix.inputs[2])
    o = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(mix.outputs[0], o.inputs["Surface"])
    C.sa(m, "surface_render_method", "BLENDED")
    return m


def annulus(name, r1, r2, mat, seg=192, rings=12):
    vs, fs, uvs = [], [], []
    for i in range(rings + 1):
        rr = r1 + (r2 - r1) * i / rings
        for j in range(seg):
            a = 2 * math.pi * j / seg
            vs.append((rr * math.cos(a), rr * math.sin(a), 0))
    for i in range(rings):
        for j in range(seg):
            a, b = i * seg + j, i * seg + (j + 1) % seg
            fs.append((a, b, b + seg, a + seg))
            for (ii, jj) in ((i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)):
                uvs += [ii / rings, jj / seg]
    ob = C.mesh_obj(name, vs, fs, mat, smooth=False)
    ob.data.uv_layers.new(name="UVMap").data.foreach_set("uv", uvs)
    return ob


def time_driver(nt_owner, frames, rate):
    """a Value node whose output goes 0 -> rate*frames linearly (animated shaders)."""
    v = nt_owner.node_tree.nodes.new("ShaderNodeValue")
    v.outputs[0].default_value = 0.0
    dp = v.outputs[0].path_from_id("default_value")
    nt = nt_owner.node_tree
    nt.keyframe_insert(dp, frame=1)
    v.outputs[0].default_value = rate * frames
    nt.keyframe_insert(dp, frame=frames + 1)
    try:
        fcs = nt.animation_data.action.fcurves
    except AttributeError:
        from bpy_extras import anim_utils
        fcs = anim_utils.action_get_channelbag_for_slot(nt.animation_data.action, nt.animation_data.action_slot).fcurves
    for fc in fcs:
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"
    return v.outputs[0]


def spin(ob, frames, total_angle, axis=2):
    ob.rotation_mode = "XYZ"
    r0 = list(ob.rotation_euler)
    ob.keyframe_insert("rotation_euler", frame=1)
    r1 = list(r0)
    r1[axis] += total_angle
    ob.rotation_euler = r1
    ob.keyframe_insert("rotation_euler", frame=frames + 1)
    ad = ob.animation_data
    try:
        fcs = ad.action.fcurves
    except AttributeError:
        from bpy_extras import anim_utils
        fcs = anim_utils.action_get_channelbag_for_slot(ad.action, ad.action_slot).fcurves
    for fc in fcs:
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"
    ob.rotation_euler = r0


def make_planet(name, kind, size, seed, frames, spin_turns, ring=False, tilt=0.0, atmosphere=True, segs=96):
    mat, atm = planet_material(kind, seed, name, size=size)
    ob = C.uv_sphere(name, size, mat, segs, segs // 2)
    ob.rotation_mode = "XYZ"
    ob.rotation_euler = (tilt, 0, 0)
    spin(ob, frames, 2 * math.pi * spin_turns)
    if kind == "ocean":
        cm = cloud_material(seed, size=size)
        tv = time_driver(cm, frames, 0.004)
        nt = cm.node_tree
        nz = [n for n in nt.nodes if n.type == "TEX_NOISE"][0]
        nt.links.new(tv, nz.inputs["W"])
        cl = C.uv_sphere(name + "_clouds", size * 1.012, cm, segs, segs // 2)
        cl.parent = ob
    if atmosphere and kind in ("ocean", "gas", "ice", "rocky", "lava"):
        strength = {"ocean": 2.5, "gas": 1.2, "ice": 1.8, "rocky": 0.6, "lava": 1.2}[kind]
        sh = C.uv_sphere(name + "_atmo", size * 1.02, glow_shell_material(name + "_atm", atm, strength * 0.7, 4.0), segs, segs // 2)
        sh.parent = ob
    if ring:
        rg = annulus(name + "_ring", size * 1.35, size * 2.3, ring_material(seed, atm))
        rg.parent = ob
    if kind == "gas":                                   # bands flow slowly
        nt = mat.node_tree
        nz = [n for n in nt.nodes if n.type == "TEX_NOISE"][0]
        nt.links.new(time_driver(mat, frames, 0.003), nz.inputs["W"])
    return ob


def star_object(name, size, color, strength=6.0, cam=None):
    m = C.mat(name + "_mat", color, rough=1.0, emission=color, strength=strength)
    b = C.bsdf(m)
    nz = C.node(m, "ShaderNodeTexNoise", (-500, 0))
    nz.inputs["Scale"].default_value = 18.0
    nz.inputs["Detail"].default_value = 6.0
    cr = C.ramp(m, [(0.36, tuple(c ** 2.2 * 0.35 for c in color)), (0.62, tuple(c ** 1.5 for c in color))])
    C.link(m, nz.outputs["Fac"], cr.inputs[0])
    C.link(m, cr.outputs[0], b.inputs["Emission Color"])
    ob = C.uv_sphere(name, size, m, 64, 32)
    if cam is not None:                                   # soft corona that always faces the camera
        billboard_glow(name + "_corona", (0, 0, 0), size * 3.0, tuple(c ** 2 for c in color), 1.3, cam)
    return ob


def points_object(name, P, cols, radii, mat_strength=1.0):
    """point cloud (mesh -> Geometry Nodes 'Mesh to Points'), colour per point in attribute 'col'."""
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(P))
    me.vertices.foreach_set("co", np.asarray(P, np.float32).ravel())
    ca = me.attributes.new("col", "FLOAT_COLOR", "POINT")
    rgba = np.ones((len(P), 4), np.float32)
    rgba[:, :3] = cols
    ca.data.foreach_set("color", rgba.ravel())
    ra = me.attributes.new("rad", "FLOAT", "POINT")
    ra.data.foreach_set("value", np.asarray(radii, np.float32))
    me.update()
    ob = C.link_obj(bpy.data.objects.new(name, me))
    ng = bpy.data.node_groups.new(name + "_gn", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gi = ng.nodes.new("NodeGroupInput")
    go = ng.nodes.new("NodeGroupOutput")
    mtp = ng.nodes.new("GeometryNodeMeshToPoints")
    na = ng.nodes.new("GeometryNodeInputNamedAttribute")
    na.data_type = "FLOAT"
    na.inputs["Name"].default_value = "rad"
    ng.links.new(gi.outputs[0], mtp.inputs["Mesh"])
    ng.links.new(na.outputs["Attribute"], mtp.inputs["Radius"])
    sm = ng.nodes.new("GeometryNodeSetMaterial")
    m = bpy.data.materials.new(name + "_mat")
    C.sa(m, "use_nodes", True)
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    at = nt.nodes.new("ShaderNodeAttribute")
    at.attribute_name = "col"
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = mat_strength
    nt.links.new(at.outputs["Color"], em.inputs["Color"])
    o = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(em.outputs[0], o.inputs["Surface"])
    sm.inputs["Material"].default_value = m
    ng.links.new(mtp.outputs[0], sm.inputs["Geometry"])
    ng.links.new(sm.outputs[0], go.inputs[0])
    mod = ob.modifiers.new("points", "NODES")
    mod.node_group = ng
    return ob


def billboard_glow(name, loc, size, color, strength, cam):
    """soft round glow facing the camera (galaxy cores, young stars)."""
    m = bpy.data.materials.new(name)
    C.sa(m, "use_nodes", True)
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    gr = nt.nodes.new("ShaderNodeTexGradient")
    gr.gradient_type = "SPHERICAL"
    nt.links.new(tc.outputs["Object"], gr.inputs["Vector"])
    pw = nt.nodes.new("ShaderNodeMath")
    pw.operation = "POWER"
    nt.links.new(gr.outputs["Fac"], pw.inputs[0])
    pw.inputs[1].default_value = 3.0
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*color, 1)
    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    nt.links.new(pw.outputs[0], mul.inputs[0])
    mul.inputs[1].default_value = strength
    nt.links.new(mul.outputs[0], em.inputs["Strength"])
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    add = nt.nodes.new("ShaderNodeAddShader")
    nt.links.new(tr.outputs[0], add.inputs[0])
    nt.links.new(em.outputs[0], add.inputs[1])
    o = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(add.outputs[0], o.inputs["Surface"])
    C.sa(m, "surface_render_method", "BLENDED")
    ob = C.mesh_obj(name, [(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [(0, 1, 2, 3)], m, smooth=False)
    ob.location = Vector(loc)
    ob.scale = (size, size, size)
    con = ob.constraints.new("TRACK_TO")
    con.target = cam
    con.track_axis = "TRACK_Z"
    con.up_axis = "UP_Y"
    C.sa(ob, "visible_shadow", False)
    return ob


# ---------------------------------------------------------------- cameras
def cam_orbit(N, center, r0, r1, h0, h1, a0, a1, target_off=(0, 0, 0)):
    u = ease(np.linspace(0, 1, N)) * 0.6 + np.linspace(0, 1, N) * 0.4
    ang = a0 + (a1 - a0) * u
    rad = r0 + (r1 - r0) * u
    h = h0 + (h1 - h0) * u
    pos = np.stack([center[0] + rad * np.cos(ang), center[1] + rad * np.sin(ang), center[2] + h], 1)
    tgt = np.tile(np.asarray(center, float) + np.asarray(target_off, float), (N, 1))
    return pos, tgt


def cam_line(N, a, b, look):
    u = np.linspace(0, 1, N)[:, None]
    pos = np.asarray(a, float) * (1 - u) + np.asarray(b, float) * u
    look = np.asarray(look, float)
    tgt = look if look.ndim == 2 else np.tile(look, (N, 1))
    return pos, tgt


# ---------------------------------------------------------------- scenes
def scene_solar(p, r, N, cam):
    sp = p["speed"]
    star = star_object("Star", p["star_size"], p["star_color"], 2.0, cam)
    C.point((0, 0, 0), 30000.0 * p["light"], p["star_size"], p["star_color"])
    orbit_m = C.emission_mat("Orbit", (0.55, 0.7, 1.0), 0.22)
    far = 0
    for i, pl in enumerate(p["planets"]):
        piv = C.link_obj(bpy.data.objects.new(f"Pivot{i}", None))
        piv.rotation_euler = (pl["tilt"], 0, pl["phase"])
        ob = make_planet(f"P{i}", pl["kind"], min(1.15, max(0.5, pl["size"] * 1.9)), pl["seed"], N, pl["spin"] * sp * N / p["fps"] / 10, pl["ring"],
                         r.uniform(-0.4, 0.4), segs=64)
        ob.parent = piv
        ob.location = (pl["orbit"], 0, 0)
        spin(piv, N, pl["speed"] * sp * N / p["fps"] / 6)
        tor = C.torus_mesh(f"OrbitRing{i}", pl["orbit"], 0.012, orbit_m, 256, 6)
        to = C.link_obj(bpy.data.objects.new(f"OrbitRing{i}", tor))
        to.rotation_euler = (pl["tilt"], 0, 0)
        C.sa(to, "visible_shadow", False)
        far = max(far, pl["orbit"])
    a0 = r.uniform(0, 6.28)
    C.sun(1.6 * p["light"], elev=35, azim=math.degrees(a0) + 90, color=(0.8, 0.88, 1.0), angle=8)   # fill: night sides stay readable
    pos, tgt = cam_orbit(N, (0, 0, 0), far * 1.25, far * 0.8, far * 0.55, far * 0.2, a0, a0 + r.choice([-1, 1]) * r.uniform(0.6, 1.1))
    return pos, tgt, np.full(N, 32.0), False


def scene_planet(p, r, N, cam):
    sp = p["speed"]
    pl = p["planet"]
    ob = make_planet("World", pl["kind"], pl["size"], pl["seed"], N, pl["spin"] * sp * N / p["fps"] / 20, pl["ring"], pl["tilt"])
    a0 = r.uniform(0, 6.28)
    src = a0 + r.choice([-1, 1]) * r.uniform(0.9, 1.5)             # light from the side: a crisp day/night line
    C.sun(4.2 * p["light"], elev=r.uniform(5, 25), azim=math.degrees(src) + 90, color=(1.0, 0.96, 0.9), angle=0.5)
    C.sun(0.5 * p["light"], elev=20, azim=math.degrees(a0) + 90, color=tuple(0.4 + 0.6 * c for c in p["colors"][1]), angle=15)
    for k in range(p["moons"]):
        piv = C.link_obj(bpy.data.objects.new(f"MoonPivot{k}", None))
        piv.rotation_euler = (r.uniform(-0.3, 0.3), 0, r.uniform(0, 6.28))
        mo = make_planet(f"Moon{k}", r.choice(["rocky", "ice"]), r.uniform(0.18, 0.45), r.randint(1, 10 ** 6), N, 0.1,
                         atmosphere=False, segs=48)
        mo.parent = piv
        mo.location = (r.uniform(6.5, 11), 0, 0)
        spin(piv, N, r.uniform(0.25, 0.6) * sp * r.choice([-1, 1]))
    mode = r.choice(["push", "orbit", "rise"])
    if mode == "push":
        pos, tgt = cam_orbit(N, (0, 0, 0), 22, 9.5, 2.5, 0.8, a0, a0 + 0.35, (0, 0, 0))
    elif mode == "orbit":
        pos, tgt = cam_orbit(N, (0, 0, 0), 12, 11, 1.5, 3.0, a0, a0 + r.choice([-1, 1]) * 1.1)
    else:
        pos, tgt = cam_orbit(N, (0, 0, 0), 14, 10, -4.0, 4.0, a0, a0 + 0.5)
    return pos, tgt, np.full(N, 40.0), False


def disk_material(name, p, frames, inner, outer, lensed=False):
    m = bpy.data.materials.new(name)
    C.sa(m, "use_nodes", True)
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    N_, L = nt.nodes, nt.links

    def math_(op, a, b=None):
        n = N_.new("ShaderNodeMath")
        n.operation = op
        for k, v in enumerate((a, b)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                n.inputs[k].default_value = v
            else:
                L.new(v, n.inputs[k])
        return n.outputs[0]

    tc = N_.new("ShaderNodeTexCoord")
    sep = N_.new("ShaderNodeSeparateXYZ")
    L.new(tc.outputs["Object"], sep.inputs[0])
    x, y = sep.outputs["X"], sep.outputs["Y"]
    rr = math_("SQRT", math_("ADD", math_("MULTIPLY", x, x), math_("MULTIPLY", y, y)))
    ang = math_("ARCTAN2", y, x)
    # differential rotation: angle - t * k / r^1.5
    tv = N_.new("ShaderNodeValue")
    dp = tv.outputs[0].path_from_id("default_value")
    tv.outputs[0].default_value = 0.0
    nt.keyframe_insert(dp, frame=1)
    tv.outputs[0].default_value = frames / p["fps"] * p["speed"] * 2.2 * p["spin"]
    nt.keyframe_insert(dp, frame=frames + 1)
    try:
        fcs = nt.animation_data.action.fcurves
    except AttributeError:
        from bpy_extras import anim_utils
        fcs = anim_utils.action_get_channelbag_for_slot(nt.animation_data.action, nt.animation_data.action_slot).fcurves
    for fc in fcs:
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"
    ang_t = math_("SUBTRACT", ang, math_("DIVIDE", tv.outputs[0], math_("POWER", rr, 1.5)))
    cx = math_("MULTIPLY", math_("COSINE", ang_t), 2.0)
    cy = math_("MULTIPLY", math_("SINE", ang_t), 2.0)
    comb = N_.new("ShaderNodeCombineXYZ")
    L.new(math_("MULTIPLY", rr, 3.0), comb.inputs["X"])
    L.new(cx, comb.inputs["Y"])
    L.new(cy, comb.inputs["Z"])
    nz = N_.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 1.3
    nz.inputs["Detail"].default_value = 10.0
    nz.inputs["Roughness"].default_value = 0.62
    nz.inputs["Distortion"].default_value = 0.3
    L.new(comb.outputs[0], nz.inputs["Vector"])
    streak = math_("POWER", nz.outputs["Fac"], 2.2)
    # radial profile: 0 at the inner edge -> bright -> fade out
    u = math_("DIVIDE", math_("SUBTRACT", rr, inner), outer - inner)
    u = math_("MINIMUM", math_("MAXIMUM", u, 0.0), 1.0)
    rise = math_("MINIMUM", math_("MULTIPLY", u, 18.0), 1.0)
    fall = math_("POWER", math_("SUBTRACT", 1.0, u), 2.4)
    prof = math_("MULTIPLY", rise, fall)
    # Doppler beaming: the side moving towards us is brighter
    dop = math_("ADD", 1.0, math_("MULTIPLY", math_("DIVIDE", y, math_("MAXIMUM", rr, 0.01)), 0.55 * p["spin"]))
    inten = math_("MULTIPLY", math_("MULTIPLY", prof, math_("ADD", 0.25, math_("MULTIPLY", streak, 2.6))), dop)
    col = N_.new("ShaderNodeValToRGB")
    hot = p["hot"]
    els = col.color_ramp.elements
    els[0].position, els[0].color = 0.0, (1.0, 0.92, 0.8, 1)
    els[1].position, els[1].color = 1.0, (0.25, 0.02, 0.005, 1)
    e2 = els.new(0.12)
    e2.color = (*hot, 1)
    e3 = els.new(0.45)
    e3.color = (hot[0] * 0.85, hot[1] * 0.35, hot[2] * 0.1, 1)
    L.new(u, col.inputs[0])
    em = N_.new("ShaderNodeEmission")
    L.new(col.outputs[0], em.inputs["Color"])
    L.new(math_("MULTIPLY", inten, 1.25 if not lensed else 0.85), em.inputs["Strength"])
    tr = N_.new("ShaderNodeBsdfTransparent")
    mix = N_.new("ShaderNodeMixShader")
    L.new(math_("MINIMUM", math_("MULTIPLY", inten, 2.5), 1.0), mix.inputs[0])
    L.new(tr.outputs[0], mix.inputs[1])
    L.new(em.outputs[0], mix.inputs[2])
    o = N_.new("ShaderNodeOutputMaterial")
    L.new(mix.outputs[0], o.inputs["Surface"])
    C.sa(m, "surface_render_method", "BLENDED")
    return m


def scene_blackhole(p, r, N, cam):
    hole = C.uv_sphere("EventHorizon", 1.0, C.emission_mat("Void", (0, 0, 0), 0.0), 64, 32)
    disk = annulus("AccretionDisk", 1.55, 7.5, disk_material("Disk", p, N, 1.55, 7.5), 256, 48)
    halo = annulus("LensedDisk", 1.07, 2.3, disk_material("Lensed", p, N, 1.07, 2.3, True), 256, 24)
    con = halo.constraints.new("TRACK_TO")
    con.target = cam
    con.track_axis = "TRACK_Z"
    con.up_axis = "UP_Y"
    ring = annulus("PhotonRing", 1.03, 1.06, C.emission_mat("Photon", (1.0, 0.85, 0.65), 5.0), 256, 2)
    con = ring.constraints.new("TRACK_TO")
    con.target = cam
    con.track_axis = "TRACK_Z"
    con.up_axis = "UP_Y"
    for ob in (disk, halo, ring):
        C.sa(ob, "visible_shadow", False)
    a0 = r.uniform(0, 6.28)
    tilt = p["disk_tilt"]
    pos, tgt = cam_orbit(N, (0, 0, 0), 17, 10.5, 17 * tilt * 1.9, 10.5 * tilt * 1.3, a0, a0 + r.choice([-1, 1]) * r.uniform(0.4, 0.8))
    return pos, tgt, np.linspace(32, 42, N), False


def scene_galaxy(p, r, N, cam):
    g = np.random.default_rng(p["seed"])
    n = int(p["points"])
    nb = int(n * p["bulge"])
    na = n - nb
    arms = p["arms"]
    rr = np.clip(g.exponential(3.2, na) + 0.6, 0.6, 12)
    arm = g.integers(0, arms, na)
    th = arm * 2 * np.pi / arms + np.log(rr / 0.6) / math.tan(p["pitch"] * math.pi / 2 + 0.25) + g.normal(0, 0.36, na) * (1.2 - rr / 14)
    loose = g.random(na) < 0.22                                    # stars between the arms
    th[loose] = g.uniform(0, 2 * np.pi, int(loose.sum()))
    x, y = rr * np.cos(th), rr * np.sin(th)
    z = g.normal(0, 0.06 + 0.02 * rr, na)
    cols = np.array(p["colors"])
    armc = np.where(g.random(na)[:, None] < 0.6, np.array([0.16, 0.34, 1.0]), cols[g.integers(0, 3, na)] ** 1.6)
    pink = g.random(na) < 0.04
    armc[pink] = (1.0, 0.12, 0.35)
    bx = g.normal(0, 1.0, (nb, 3)) * np.array([1.2, 1.2, 0.6]) * (0.4 + p["bulge"] * 2)
    bc = np.tile(np.array([1.0, 0.6, 0.25]), (nb, 1)) * g.uniform(0.7, 1.1, (nb, 1))
    P = np.vstack([np.stack([x, y, z], 1), bx])
    COL = np.vstack([armc, bc]) * g.lognormal(0, 0.6, (n, 1)) * 0.9
    RAD = np.r_[g.uniform(0.005, 0.011, na) * np.where(pink, 2.2, 1.0), g.uniform(0.005, 0.009, nb)]
    gal = points_object("Galaxy", P, COL, RAD, 1.15 * p["light"])
    core = billboard_glow("Core", (0, 0, 0), 4.2, (1.0, 0.55, 0.22), 1.0 * p["light"], cam)
    core.parent = gal
    gal.rotation_euler = (r.uniform(-0.2, 0.2), r.uniform(-0.2, 0.2), 0)
    spin(gal, N, -0.25 * p["speed"] * N / p["fps"] / 30)
    a0 = r.uniform(0, 6.28)
    pos, tgt = cam_orbit(N, (0, 0, 0), 24, 13, 18, 6.5, a0, a0 + r.choice([-1, 1]) * 0.9)
    return pos, tgt, np.full(N, 35.0), False


def nebula_card_material(name, p, seed, dark=False):
    r = random.Random(seed)
    m = bpy.data.materials.new(name)
    C.sa(m, "use_nodes", True)
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    N_, L = nt.nodes, nt.links
    tc = N_.new("ShaderNodeTexCoord")
    nz = N_.new("ShaderNodeTexNoise")
    nz.noise_dimensions = "4D"
    nz.inputs["Scale"].default_value = r.uniform(1.6, 2.8)
    nz.inputs["Detail"].default_value = 6.0
    nz.inputs["Roughness"].default_value = 0.66
    nz.inputs["Distortion"].default_value = r.uniform(0.2, 0.9)
    nz.inputs["W"].default_value = r.uniform(0, 100)
    L.new(tc.outputs["Object"], nz.inputs["Vector"])
    gr = N_.new("ShaderNodeTexGradient")
    gr.gradient_type = "SPHERICAL"
    L.new(tc.outputs["Object"], gr.inputs["Vector"])
    dens = N_.new("ShaderNodeMath")
    dens.operation = "MULTIPLY"
    L.new(nz.outputs["Fac"], dens.inputs[0])
    L.new(gr.outputs["Fac"], dens.inputs[1])
    cr = N_.new("ShaderNodeValToRGB")
    e = cr.color_ramp.elements
    e[0].position, e[0].color = 0.2, (0, 0, 0, 1)
    e[1].position, e[1].color = 0.46, (1, 1, 1, 1)
    L.new(dens.outputs[0], cr.inputs[0])
    sep = N_.new("ShaderNodeSeparateColor")
    L.new(cr.outputs[0], sep.inputs[0])
    tr = N_.new("ShaderNodeBsdfTransparent")
    mix = N_.new("ShaderNodeMixShader")
    if dark:
        a = N_.new("ShaderNodeMath")
        a.operation = "MULTIPLY"
        L.new(sep.outputs[0], a.inputs[0])
        a.inputs[1].default_value = 0.8
        em = N_.new("ShaderNodeEmission")
        em.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1)
        L.new(a.outputs[0], mix.inputs[0])
        L.new(tr.outputs[0], mix.inputs[1])
        L.new(em.outputs[0], mix.inputs[2])
    else:
        cols = p["colors"]
        c2 = N_.new("ShaderNodeTexNoise")
        c2.inputs["Scale"].default_value = 0.8
        L.new(tc.outputs["Object"], c2.inputs["Vector"])
        pal = N_.new("ShaderNodeValToRGB")
        pe = pal.color_ramp.elements
        pe[0].position, pe[0].color = 0.35, (*(c ** 1.5 for c in cols[0]), 1)
        pe[1].position, pe[1].color = 0.65, (*(c ** 1.5 for c in cols[1]), 1)
        p3 = pe.new(0.5)
        p3.color = (*(c ** 1.5 for c in cols[2]), 1)
        L.new(c2.outputs["Fac"], pal.inputs[0])
        em = N_.new("ShaderNodeEmission")
        L.new(pal.outputs[0], em.inputs["Color"])
        st = N_.new("ShaderNodeMath")
        st.operation = "MULTIPLY"
        L.new(sep.outputs[0], st.inputs[0])
        st.inputs[1].default_value = r.uniform(0.22, 0.45) * p["light"]
        L.new(st.outputs[0], em.inputs["Strength"])
        add = N_.new("ShaderNodeAddShader")
        L.new(tr.outputs[0], add.inputs[0])
        L.new(em.outputs[0], add.inputs[1])
        mix = add
    o = N_.new("ShaderNodeOutputMaterial")
    L.new(mix.outputs[0], o.inputs["Surface"])
    C.sa(m, "surface_render_method", "BLENDED")
    return m


def scene_nebula(p, r, N, cam):
    bpy.context.scene.cycles.transparent_max_bounces = 48 if hasattr(bpy.context.scene, "cycles") else 0
    n = p["cards"]
    for i in range(n):
        dark = i % 5 == 4
        m = nebula_card_material(f"Neb{i}", p, p["seed"] + i * 13, dark)
        s = r.uniform(18, 40)
        ob = C.mesh_obj(f"Card{i}", [(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [(0, 1, 2, 3)], m, smooth=False)
        ob.location = (r.uniform(-14, 14), -10 + i * (95 / n) + r.uniform(-3, 3), r.uniform(-8, 8))
        ob.rotation_euler = (math.pi / 2 + r.uniform(-0.35, 0.35), r.uniform(0, 6.28), r.uniform(-0.35, 0.35))
        ob.scale = (s, s, s)
        C.sa(ob, "visible_shadow", False)
    g = np.random.default_rng(p["seed"])
    k = 2500
    P = np.stack([g.uniform(-45, 45, k), g.uniform(-20, 110, k), g.uniform(-30, 30, k)], 1)
    lane = (np.abs(P[:, 0]) < 4) & (np.abs(P[:, 2]) < 4)
    P[lane, 0] += 8 * np.sign(P[lane, 0] + 1e-6)
    COL = np.where(g.random((k, 1)) < 0.7, np.array([0.85, 0.9, 1.0]), np.array([1.0, 0.8, 0.6])) * g.lognormal(0, 0.6, (k, 1))
    points_object("Stars", P, COL, g.uniform(0.012, 0.03, k), 2.0)
    for j in range(4):
        loc = (r.uniform(-10, 10), r.uniform(10, 80), r.uniform(-5, 5))
        billboard_glow(f"Young{j}", loc, r.uniform(0.5, 1.1), (0.75, 0.88, 1.0), 2.0 * p["light"], cam)
        C.point(loc, 800.0, 0.5, (0.8, 0.9, 1.0))
    y0, y1 = -60, -60 + 85 * min(1.4, p["speed"])
    pos, tgt = cam_line(N, (r.uniform(-4, 4), y0, r.uniform(-3, 3)), (r.uniform(-4, 4), y1, r.uniform(-3, 3)), (0, 120, 0))
    tgt = pos + np.array([0, 40, 0]) + np.stack([np.sin(np.linspace(0, 2, N)) * 6, np.zeros(N), np.cos(np.linspace(0, 1.5, N)) * 3], 1)
    return pos, tgt, np.full(N, 30.0), False


def rock_mesh(name, seed):
    import bmesh
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=3, radius=1.0)
    off = Vector((seed * 1.7, seed * 2.3, seed * 0.9))
    sq = Vector((random.Random(seed).uniform(0.6, 1.0), random.Random(seed + 1).uniform(0.6, 1.0), 1.0))
    for v in bm.verts:
        d = 1 + 0.35 * noise.noise(v.co * 1.3 + off) + 0.12 * noise.noise(v.co * 4.0 + off)
        v.co = Vector((v.co.x * sq.x, v.co.y * sq.y, v.co.z * sq.z)) * d
    bm.to_mesh(me)
    bm.free()
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    return me


def scene_asteroids(p, r, N, cam):
    host = make_planet("Host", p["host"], 40.0, r.randint(1, 10 ** 6), N, 0.02, p["host"] == "gas", 0.2)
    host.location = (r.uniform(-60, 60), 260, r.uniform(-40, 10))
    az = r.uniform(-50, 50)
    C.sun(5.0 * p["light"], elev=r.uniform(15, 35), azim=az, color=(1.0, 0.9, 0.76), angle=0.5)
    C.sun(1.2 * p["light"], elev=-20, azim=az + 180, color=tuple(0.35 + 0.65 * c for c in p["colors"][1]), angle=10)      # faint bounce light
    rm = C.mat("Rock", (0.32, 0.29, 0.26), rough=0.92)
    nz = C.node(rm, "ShaderNodeTexNoise", (-500, 0))
    nz.inputs["Scale"].default_value = 6.0
    nz.inputs["Detail"].default_value = 10.0
    bump = C.node(rm, "ShaderNodeBump", (-250, -200))
    bump.inputs["Strength"].default_value = 0.9
    C.link(rm, nz.outputs["Fac"], bump.inputs["Height"])
    C.link(rm, bump.outputs[0], C.bsdf(rm).inputs["Normal"])
    tint = r.choice([(0.42, 0.33, 0.25), (0.5, 0.31, 0.19), (0.34, 0.34, 0.38)])
    cr = C.ramp(rm, [(0.3, tuple(c * 0.5 for c in tint)), (0.7, tint)])
    C.link(rm, nz.outputs["Fac"], cr.inputs[0])
    C.link(rm, cr.outputs[0], C.bsdf(rm).inputs["Base Color"])
    meshes = [rock_mesh(f"RockMesh{i}", p["seed"] % 1000 + i) for i in range(8)]
    for me in meshes:
        me.materials.append(rm)
    g = np.random.default_rng(p["seed"])
    for i in range(p["rocks"]):
        y = g.uniform(-20, 170)
        x = g.normal(0, 14)
        z = g.normal(0, 3.5)
        if abs(x) < 2.0 and abs(z) < 2.0:                      # keep the camera lane clear
            x += 4 * np.sign(x or 1)
        s = float(np.clip(g.lognormal(-1.0, 0.8), 0.08, 3.0))
        ob = C.instance(f"Rock{i}", meshes[i % 8], (x, y, z), scale=(s, s, s))
        ob.rotation_mode = "XYZ"
        ob.rotation_euler = tuple(g.uniform(0, 6.28, 3))
        spin(ob, N, float(g.uniform(-1, 1)) * p["speed"] * 2.0, int(g.integers(0, 3)))
    y1 = 120 * min(1.4, p["speed"])
    pos, tgt = cam_line(N, (0, -35, 0.5), (r.uniform(-3, 3), -35 + y1, r.uniform(-1, 1.5)), (0, 0, 0))
    tgt = pos + np.array([0, 30, 0]) + np.stack([np.sin(np.linspace(0, 3, N)) * 5, np.zeros(N), np.sin(np.linspace(0, 2, N)) * 2], 1)
    return pos, tgt, np.full(N, 28.0), True


SCENES = {"solar": scene_solar, "planet": scene_planet, "blackhole": scene_blackhole, "galaxy": scene_galaxy,
          "nebula": scene_nebula, "asteroids": scene_asteroids}


def build(job):
    p = job["scene"]
    r = random.Random(p["seed"] + 5)
    N = int(p["frames"])
    sc = bpy.context.scene
    if sc.render.engine == "CYCLES":
        sc.cycles.transparent_max_bounces = 48
        sc.cycles.max_bounces = 6
        sc.cycles.glossy_bounces = 2
        sc.cycles.diffuse_bounces = 1
        sc.cycles.transmission_bounces = 2
        if p["kind"] in ("nebula", "galaxy", "blackhole"):      # pure glow, no lit surfaces: no lighting noise to
            sc.cycles.samples = min(sc.cycles.samples, 6)     # denoise -> few anti-aliasing samples are enough
            sc.cycles.use_denoising = False
    sc.view_settings.look = "AgX - Base Contrast" if "AgX - Base Contrast" in [
        i.identifier for i in sc.view_settings.bl_rna.properties["look"].enum_items] else sc.view_settings.look
    world_space(p, r)
    cam = C.make_camera(35)
    pos, tgt, lens, dof = SCENES[p["kind"]](p, r, N, cam)
    lens = np.asarray(lens, float) * {"wide": 0.72, "close": 1.4}.get(p.get("camera"), 1.0)
    C.bake_camera(cam, pos, tgt, lens, np.full(N, 2.8), [0], alpha=0.05, dof=dof)
    for m in bpy.data.materials:                         # glowing things are seen, not used as lights (lamps light the
        C.sa(getattr(m, "cycles", None), "emission_sampling", "NONE")   # scene) -> Cycles skips sampling thousands of emitters
    scene = Scene()
    scene.frames = N
    scene.info = {"category": "space", "kind": p["kind"], "frames": N, "fps": p["fps"]}
    scene.update = lambda f: None
    return scene
