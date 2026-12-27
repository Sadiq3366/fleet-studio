"""The "lab" look inside Blender: a warm studio, stone stands, glossy bodies. Draws the positions lab_sim.py saved.

job: scene = json {prims:[...], bodies:[...], balls, hair, cam}, sim = npz with every frame."""
import json
import math

import bpy
import numpy as np
from mathutils import Matrix, Vector

import common as C

PAINT = {"red": (.62, .012, .02), "blue": (.01, .10, .62), "green": (.01, .36, .05), "purple": (.17, .02, .52), "teal": (.0, .27, .30),
         "orange": (.85, .16, .01), "pink": (.80, .03, .26), "yellow": (.80, .50, .01)}


# the studio of a video: colour of the wall (upper, lower part), brightness of the wall, marble (veins, middle, stone), granite tint
LOOKS = {"beige": ((1, .925, .83), (1, .86, .70), 1.0, ((.30, .30, .32), (.62, .62, .63), (.80, .79, .77)), (1, 1, 1)),
         "sage": ((.80, .90, .76), (.70, .80, .60), .86, ((.10, .22, .16), (.45, .56, .50), (.78, .80, .76)), (.86, .95, .88)),
         "dusk": ((.70, .82, 1.0), (.60, .68, .92), .84, ((.12, .16, .28), (.50, .54, .64), (.79, .80, .82)), (.86, .92, 1.0)),
         "blush": ((1, .80, .76), (.96, .66, .60), .92, ((.42, .20, .16), (.70, .52, .47), (.84, .76, .72)), (1.0, .90, .86)),
         "ocean": ((.28, .55, .78), (.16, .36, .58), .80, ((.30, .30, .32), (.62, .62, .63), (.80, .79, .77)), (.95, .97, 1.0)),
         "apricot": ((1.0, .62, .30), (.92, .46, .18), .92, ((.30, .30, .32), (.62, .62, .63), (.80, .79, .77)), (1.0, .95, .88)),
         "rose": ((.94, .46, .66), (.80, .30, .50), .84, ((.30, .30, .32), (.62, .62, .63), (.80, .79, .77)), (1.0, .93, .95)),
         "mint": ((.42, .80, .74), (.26, .62, .56), .82, ((.30, .30, .32), (.62, .62, .63), (.80, .79, .77)), (.93, 1.0, .97)),
         "lilac": ((.66, .58, .92), (.50, .42, .78), .84, ((.30, .30, .32), (.62, .62, .63), (.80, .79, .77)), (.96, .94, 1.0)),
         "night": ((.55, .55, .58), (.38, .38, .42), .055, ((.30, .30, .32), (.62, .62, .63), (.80, .79, .77)), (.70, .70, .72)),
         "graphite": ((.62, .68, .80), (.40, .43, .52), .17, ((.30, .30, .32), (.62, .62, .63), (.80, .79, .77)), (.62, .63, .66))}
LOOK = ["beige"]


def studio_light():
    """a drawn 360 degree studio: warm room, big soft windows. Gives the clean highlights on glossy bodies"""
    W, H = 1024, 512
    u = (np.arange(W) + .5) / W * 360 - 180                  # 0 = +x ... Blender: centre of the picture looks along -y... +90
    v = 90 - (np.arange(H) + .5) / H * 180
    U, V = np.meshgrid(u, v[::-1])
    room = np.array([.80, .74, .66])
    im = np.ones((H, W, 3)) * room * (.30 + .42 * np.clip((V + 30) / 120, 0, 1))[..., None]

    def box(cu, cv, wu, wv, p, col=(1, .97, .92), soft=5.0):
        du = np.abs((U - cu + 180) % 360 - 180) - wu
        dv = np.abs(V - cv) - wv
        a = np.clip(.5 - np.maximum(du, dv) / soft, 0, 1)
        im[...] += (a * p)[..., None] * np.array(col)
    box(-55, 48, 26, 20, 7.5)                                # key, upper left behind the camera
    box(62, 30, 13, 30, 3.6, (1, .95, .9))                   # tall strip on the right
    box(175, 40, 40, 9, 2.6)                                 # rim from behind
    box(0, 84, 180, 7, 2.2)                                  # ceiling
    im *= np.clip(.35 + (V + 50) / 70, .25, 1)[..., None]    # darker below: bodies get weight
    img = bpy.data.images.new("studio", W, H, float_buffer=True)
    img.pixels.foreach_set(np.dstack([im, np.ones((H, W))]).astype(np.float32).ravel())
    img.pack()
    w = bpy.data.worlds.new("w")
    bpy.context.scene.world = w
    C.sa(w, "use_nodes", True)
    nt = w.node_tree
    bg = nt.nodes.get("Background") or nt.nodes.new("ShaderNodeBackground")
    e = nt.nodes.new("ShaderNodeTexEnvironment")
    e.image = img
    nt.links.new(e.outputs[0], bg.inputs[0])
    bg.inputs[1].default_value = .50


def backdrop(cam):
    """the beige wall: lighter in the middle, darker to the lower corners"""
    m = bpy.data.materials.new("wall")
    C.sa(m, "use_nodes", True)
    nt = m.node_tree
    nt.nodes.clear()
    W, H = 512, 288
    x, y = np.meshgrid(np.linspace(-1, 1, W), np.linspace(-1, 1, H))
    k = .80 + .05 * y - .62 * np.clip(-y - .2, 0, 1) ** 1.3 - .10 * np.abs(x) ** 2.2 + .035 * np.exp(-((x + .1) ** 2 + (y - .1) ** 2) * 2)
    warm = np.clip(-y * .5, 0, .5)[..., None]
    hi, lo, power = LOOKS[LOOK[0]][:3]
    im = k[..., None] * power * (np.array(hi) * (1 - warm) + np.array(lo) * warm)
    img = bpy.data.images.new("wall", W, H, float_buffer=True)
    img.pixels.foreach_set(np.dstack([im, np.ones((H, W))]).astype(np.float32).ravel())
    img.pack()
    t, e, o = nt.nodes.new("ShaderNodeTexImage"), nt.nodes.new("ShaderNodeEmission"), nt.nodes.new("ShaderNodeOutputMaterial")
    t.image, t.extension = img, "EXTEND"
    nt.links.new(t.outputs[0], e.inputs[0])
    nt.links.new(e.outputs[0], o.inputs[0])
    d = 9.0
    M = cam.matrix_world
    a = cam.data.angle_x * .5
    X, r = math.tan(a) * (d + cam["dist"]) * 1.06, bpy.context.scene.render
    Y = X * r.resolution_y / r.resolution_x
    co = [M @ Vector((sx * X, sy * Y, -(d + cam["dist"]))) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    ob = C.mesh_obj("wall", co, [(0, 1, 2, 3)], m, False)
    uv = ob.data.uv_layers.new()
    uv.data.foreach_set("uv", [0, 0, 1, 0, 1, 1, 0, 1])
    C.sa(ob, "visible_shadow", False)
    C.sa(ob, "visible_diffuse", False)


def _coords(m, scale):
    t, g = C.node(m, "ShaderNodeTexCoord"), C.node(m, "ShaderNodeMapping")
    g.inputs["Scale"].default_value = (scale,) * 3
    C.link(m, t.outputs["Object"], g.inputs["Vector"])
    return g.outputs[0]


def stone(name):
    m = C.mat(name, rough=.32, coat=.0)
    b = C.bsdf(m)
    v = _coords(m, 1.0)
    if name in ("marble", "black"):
        n = C.node(m, "ShaderNodeTexNoise")
        n.inputs["Scale"].default_value, n.inputs["Detail"].default_value = 1.7, 9
        n.inputs["Distortion"].default_value = 1.1
        C.link(m, v, n.inputs["Vector"])
        s = C.node(m, "ShaderNodeMath", operation="SUBTRACT")
        s.inputs[1].default_value = .5
        a = C.node(m, "ShaderNodeMath", operation="ABSOLUTE")
        C.link(m, n.outputs[0], s.inputs[0])
        C.link(m, s.outputs[0], a.inputs[0])
        dark, mid, base = LOOKS[LOOK[0]][3] if name == "marble" else ((.75, .72, .66), (.10, .10, .10), (.02, .02, .022))
        r = C.ramp(m, [(0, dark), (.012, mid), (.05, base), (1, base)])
        C.link(m, a.outputs[0], r.inputs[0])
        C.link(m, r.outputs[0], b.inputs["Base Color"])
        b.inputs["Roughness"].default_value = .16
        b.inputs["Coat Weight"].default_value = .35
    else:                                                    # granite: fine grains in three greys
        col = None
        for sc, lo, hi in ((34, tuple(np.array((.36, .36, .365)) * LOOKS[LOOK[0]][4]), tuple(np.array((.56, .555, .55)) * LOOKS[LOOK[0]][4])), (90, (.42, .42, .42), (1, 1, 1))):
            n = C.node(m, "ShaderNodeTexNoise")
            n.inputs["Scale"].default_value, n.inputs["Detail"].default_value = sc, 3
            C.link(m, v, n.inputs["Vector"])
            r = C.ramp(m, [(.36, lo), (.47, hi), (1, hi)])
            C.link(m, n.outputs[0], r.inputs[0])
            if col is None:
                col = r.outputs[0]
            else:
                x = C.node(m, "ShaderNodeMix", data_type="RGBA", blend_type="MULTIPLY")
                x.inputs[0].default_value = 1
                C.link(m, col, x.inputs[6])
                C.link(m, r.outputs[0], x.inputs[7])
                C.link(m, x.outputs[2], b.inputs["Base Color"])
        b.inputs["Roughness"].default_value = .42
        bp = C.node(m, "ShaderNodeBump")
        bp.inputs["Strength"].default_value, bp.inputs["Distance"].default_value = .12, .004
        C.link(m, n.outputs[0], bp.inputs["Height"])
        C.link(m, bp.outputs[0], b.inputs["Normal"])
    return m


CACHE = {}


def material(name, engine):
    cache = CACHE
    if name in cache:
        return cache[name]
    if name in ("marble", "granite", "black"):
        m = stone(name)
    elif name == "chrome":
        m = C.mat(name, (.62, .61, .60), 1, .07)
    elif name == "steel":
        m = C.mat(name, (.30, .29, .28), 1, .22)
    elif name == "gold":
        m = C.mat(name, (.95, .56, .10), 1, .10)
    elif name == "glass":
        m = C.mat(name, (.95, .97, .97), 0, .0, 0, 1.0, 1.45)
        if True:                                             # thin glass: see-through with bright edges
            nt = m.node_tree
            tr, gl, mx, fr = (nt.nodes.new(k) for k in ("ShaderNodeBsdfTransparent", "ShaderNodeBsdfGlossy", "ShaderNodeMixShader", "ShaderNodeLayerWeight"))
            tr.inputs[0].default_value = (.985, .99, .988, 1)
            gl.inputs["Roughness"].default_value = .10
            gl.inputs[0].default_value = (1, 1, 1, 1)
            fr.inputs[0].default_value = .45
            pw = nt.nodes.new("ShaderNodeMath")
            pw.operation, pw.inputs[1].default_value = "POWER", 3.2
            nt.links.new(fr.outputs["Facing"], pw.inputs[0])
            nt.links.new(pw.outputs[0], mx.inputs[0])
            nt.links.new(tr.outputs[0], mx.inputs[1])
            nt.links.new(gl.outputs[0], mx.inputs[2])
            nt.links.new(mx.outputs[0], nt.nodes["Material Output"].inputs[0])
            C.sa(m, "surface_render_method", "BLENDED")
            C.sa(m, "use_transparency_overlap", True)
    elif name.startswith("jelly:"):                          # clear and coloured: light goes through, the edges are deeper
        c = PAINT[name[6:]] if name[6:] in PAINT else PAINT["yellow"]
        m = C.mat(name, c, 0, .05, 1.0)
        nt = m.node_tree
        tr, gl, mx, fr = (nt.nodes.new(k) for k in ("ShaderNodeBsdfTransparent", "ShaderNodeBsdfPrincipled", "ShaderNodeMixShader", "ShaderNodeLayerWeight"))
        t = [x ** .30 for x in c]
        tr.inputs[0].default_value = (*[min(1, .25 + .75 * x / max(t)) for x in t], 1)
        gl.inputs["Base Color"].default_value = (*[min(1, x * 1.6 + .02) for x in c], 1)
        gl.inputs["Roughness"].default_value = .06
        fr.inputs[0].default_value = .35
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.inputs["To Min"].default_value, mr.inputs["To Max"].default_value = .22, .92
        nt.links.new(fr.outputs["Facing"], mr.inputs["Value"])
        nt.links.new(mr.outputs[0], mx.inputs[0])
        nt.links.new(tr.outputs[0], mx.inputs[1])
        nt.links.new(gl.outputs[0], mx.inputs[2])
        nt.links.new(mx.outputs[0], nt.nodes["Material Output"].inputs[0])
        C.sa(m, "surface_render_method", "BLENDED")
        C.sa(m, "use_transparency_overlap", True)
    elif name.startswith("metal:"):                          # coloured mirror balls
        m = C.mat(name, PAINT[name[6:]], 1, .12)
    elif name.startswith("hair:"):
        m = C.mat(name, PAINT[name[5:]], 0, .38, .2)
    else:                                                    # candy: deep colour under a clear coat
        c = PAINT[name]
        m = C.mat(name, c, .35, .16, 1.0)
        b = C.bsdf(m)
        lw = C.node(m, "ShaderNodeLayerWeight")
        lw.inputs[0].default_value = .35
        r = C.ramp(m, [(0, tuple(min(1, x * 1.5 + .02) for x in c)), (.75, c), (1, tuple(x * .35 for x in c))])
        C.link(m, lw.outputs["Facing"], r.inputs[0])
        C.link(m, r.outputs[0], b.inputs["Base Color"])
    cache[name] = m
    return m


def revolve(name, prof, m, seg=96, closed=True):
    """a profile [(r, z)] turned around z. closed = the profile is a loop"""
    n = len(prof)
    V = [(r * math.cos(a), r * math.sin(a), z) for r, z in prof for a in (np.arange(seg) * 2 * math.pi / seg)]
    F = [(i * seg + j, i * seg + (j + 1) % seg, ((i + 1) % n) * seg + (j + 1) % seg, ((i + 1) % n) * seg + j)
         for i in range(n if closed else n - 1) for j in range(seg)]
    ob = C.mesh_obj(name, V, F, m)
    ob.data.validate()
    return ob


def arc(cx, cz, r, a0, a1, n=6):
    return [(cx + r * math.cos(a), cz + r * math.sin(a)) for a in np.radians(np.linspace(a0, a1, n))]


def solid(q, engine):
    k, s, m = q["kind"], q["size"], material(q["mat"], engine)
    if k == "cyl":
        r, h, e = s[0], s[1], max(s[2], .002)
        ob = revolve(k, [(0.0005, -h)] + arc(r - e, -h + e, e, -90, 0) + arc(r - e, h - e, e, 0, 90) + [(0.0005, h)], m, closed=False)
    elif k == "sphere":
        ob = revolve(k, arc(0, 0, s[0], -89.9, 89.9, 48), m, closed=False)
    elif k == "capsule":
        ob = revolve(k, arc(0, -s[1], s[0], -89.9, 0, 16) + arc(0, s[1], s[0], 0, 89.9, 16), m, closed=False)
    elif k == "ring":
        ob = revolve(k, arc(s[0], 0, s[1], 0, 345, 24), m, 128)
    elif k == "funnel":
        a, b, h, t = s
        d = Vector((b - a, 2 * h)).normalized()
        nx, nz = d.y * t, -d.x * t
        ang = math.degrees(math.atan2(nz, nx))
        ob = revolve(k, arc(a, -h, t, ang - 180, ang, 8) + arc(b, h, t, ang, ang + 180, 8), m, 128)
    elif k == "cone":
        ob = revolve(k, [(0.0005, -s[2]), (s[0] - .01, -s[2]), (s[0], -s[2] + .01), (s[1], s[2] - .01), (s[1] - .01, s[2]), (.0005, s[2])], m, closed=False)
    else:                                                    # box, box with a hole
        bpy.ops.mesh.primitive_cube_add(size=2)
        ob = bpy.context.object
        ob.data.transform(Matrix.Diagonal((s[0], s[1], s[2], 1)))
        ob.data.materials.append(m)
        if s[3] > 0:
            b = ob.modifiers.new("b", "BEVEL")
            b.width, b.segments = s[3], 6
        if k == "holed":
            bpy.ops.mesh.primitive_cylinder_add(radius=s[4], depth=4 * s[2], vertices=96)
            c = bpy.context.object
            c.hide_render = True
            c.parent = ob
            c.data.materials.append(m)
            b = ob.modifiers.new("h", "BOOLEAN")
            b.operation, b.object, b.solver = "DIFFERENCE", c, "EXACT"
        for p in ob.data.polygons:
            p.use_smooth = True
        w = ob.modifiers.new("n", "WEIGHTED_NORMAL")
        w.keep_sharp = True
    return ob


def liquid(P, d, m):
    """particles -> one smooth surface (geometry nodes: points, volume, mesh, smooth)"""
    me = bpy.data.meshes.new("drops")
    me.vertices.add(len(P))
    me.vertices.foreach_set("co", P.ravel())
    ob = C.link_obj(bpy.data.objects.new("drops", me))
    ob.data.materials.append(m)
    g = bpy.data.node_groups.new("liquid", "GeometryNodeTree")
    g.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    g.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N = {k: g.nodes.new(k) for k in ("NodeGroupInput", "GeometryNodeMeshToPoints", "GeometryNodePointsToVolume", "GeometryNodeVolumeToMesh", "GeometryNodeSetPosition",
                                     "GeometryNodeInputPosition", "GeometryNodeBlurAttribute", "GeometryNodeSetShadeSmooth", "GeometryNodeSetMaterial", "NodeGroupOutput")}

    def put(n, name, v):
        for q in N[n].inputs:
            if q.name == name and q.enabled:
                try:
                    q.default_value = v
                    return
                except (TypeError, ValueError):
                    pass
    put("GeometryNodeMeshToPoints", "Radius", d * 1.05)
    for n in ("GeometryNodePointsToVolume", "GeometryNodeVolumeToMesh"):
        C.sa(N[n], "resolution_mode", "VOXEL_SIZE")
        put(n, "Resolution Mode", "Size")
        put(n, "Voxel Size", d * .5)
    put("GeometryNodePointsToVolume", "Radius", d * 1.05)
    put("GeometryNodeVolumeToMesh", "Threshold", .1)
    N["GeometryNodeBlurAttribute"].data_type = "FLOAT_VECTOR"
    put("GeometryNodeBlurAttribute", "Iterations", 7)
    put("GeometryNodeSetMaterial", "Material", m)
    chain = ["NodeGroupInput", "GeometryNodeMeshToPoints", "GeometryNodePointsToVolume", "GeometryNodeVolumeToMesh", "GeometryNodeSetPosition", "GeometryNodeSetShadeSmooth",
             "GeometryNodeSetMaterial", "NodeGroupOutput"]
    for a, b in zip(chain, chain[1:]):
        g.links.new(N[a].outputs[0], N[b].inputs[0])
    B = N["GeometryNodeBlurAttribute"]
    g.links.new(N["GeometryNodeInputPosition"].outputs[0], next(q for q in B.inputs if q.name == "Value" and q.enabled))
    g.links.new(next(q for q in B.outputs if q.enabled), N["GeometryNodeSetPosition"].inputs["Position"])
    ob.modifiers.new("liquid", "NODES").node_group = g
    return ob


class Lab:
    def __init__(self, job):
        with open(job["scene"], encoding="utf-8") as f:
            S = json.load(f)
        LOOK[0] = S.get("look") or "beige"
        D = np.load(job["sim"], allow_pickle=False)
        eng = job["engine"]
        sc = bpy.context.scene
        if eng == "CYCLES":                                  # few rays + denoiser: the studio light is soft and simple
            cy = sc.cycles
            C.sa(cy, "adaptive_threshold", .08)
            C.sa(cy, "adaptive_min_samples", 4)
            cy.max_bounces, cy.diffuse_bounces, cy.glossy_bounces, cy.transmission_bounces = 4, 1, 3, 2
            cy.transparent_max_bounces = 12
        self.D = D = {k: (D[k].astype(np.float32) / 8000 if D[k].dtype == np.int16 else D[k]) for k in D.files}
        self.frames = len(D["pos"])
        self.info = {}
        c = S["cam"]
        cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
        C.link_obj(cam)
        sc.camera = cam
        el, d = math.radians(c.get("tilt", 13)), c.get("dist", 11.0)
        at = Vector(c.get("at", (0, 0, .95)))
        cam.location = at + Vector((0, -d * math.cos(el), d * math.sin(el)))
        cam.rotation_euler = (at - cam.location).to_track_quat("-Z", "Y").to_euler()
        cam["dist"] = d
        cam.data.sensor_fit = "VERTICAL"
        cam.data.angle_y = 2 * math.atan(c.get("height", 2.7) / 2 / d)
        bpy.context.view_layer.update()
        studio_light()
        r = sc.render
        cam.data.sensor_fit = "HORIZONTAL"
        cam.data.angle_x = 2 * math.atan(c.get("height", 2.7) / 2 / d * r.resolution_x / r.resolution_y)
        bpy.context.view_layer.update()
        backdrop(cam)
        key = bpy.data.lights.new("key", "AREA")
        key.energy, key.size, key.color = 640, 1.7, (1, .955, .89)
        k = C.link_obj(bpy.data.objects.new("key", key))
        k.location = (-3.6, -3.4, 5.6)
        k.rotation_euler = (Vector((0, 0, .6)) - k.location).to_track_quat("-Z", "Y").to_euler()
        self.prims, self.reach = [], {}
        for i, q in enumerate(S["prims"]):
            if q["mat"] == "none":
                continue
            ob = solid(q, eng)
            ob.rotation_mode = "QUATERNION"
            self.prims.append((i, ob))
            self.reach[i] = sum(q["size"][:2]) if q["kind"] != "sphere" else q["size"][0]
        self.bodies = []
        for i, b in enumerate(S["bodies"]):
            f = D[f"face{i}"]
            ob = C.mesh_obj(f"body{i}", D[f"skin{i}"][0], [tuple(int(x) for x in t if x >= 0) for t in f], material(b["mat"], eng))
            self.bodies.append((i, ob))
        self.balls = None
        if "balls" in D and len(D["balls"]):
            pts = bpy.data.meshes.new("pts")
            pts.vertices.add(D["balls"].shape[1])
            host = C.link_obj(bpy.data.objects.new("pts", pts))
            mats = S["balls"]["mats"]
            self.balls = host
            ball = revolve("ball", arc(0, 0, S["balls"]["r"], -89.9, 89.9, 20), material(mats[0], eng), 32, False)
            ball.parent = host
            host.instance_type = "VERTS"
            host.show_instancer_for_render = False
        self.fluid = None
        if "fluid" in D:
            self.fluid = liquid(D["fluid"][0], S["fluid"]["d"], material(S["fluid"]["mat"], eng))
        self.hair = None
        if "hair" in D and len(D["hair"]):
            _, n, m, _ = D["hair"].shape
            hc = bpy.data.hair_curves.new("hair")
            hc.add_curves([m] * n)
            r0 = S["hair"]["r"]
            rad = np.tile(r0 * np.linspace(1, .45, m), n).astype(np.float32)
            a = hc.attributes.get("radius") or hc.attributes.new("radius", "FLOAT", "POINT")
            a.data.foreach_set("value", rad)
            try:
                hc.set_types(type="CATMULL_ROM")
            except Exception:                                # noqa: BLE001
                pass
            hc.materials.append(material(S["hair"]["mat"], eng))
            self.hair = C.link_obj(bpy.data.objects.new("hair", hc))
            if eng == "EEVEE":
                C.sa(sc.render, "hair_type", "STRIP")
                C.sa(sc.render, "hair_subdiv", 1)

        self.move = [i for i, _ in self.prims if np.ptp(D["pos"][:, i], 0).max() > 1e-6 or np.ptp(D["rot"][:, i], 0).max() > 1e-6]
        self.stage, self.first = job.get("crop"), -1
        self.boxes = self._boxes(cam, sc) if self.stage else None
        if self.stage:
            self.info["boxes"] = self.boxes

    def _boxes(self, cam, sc):
        """per frame the part of the picture that can change: moving things, their shadow and mirror image"""
        W, H = sc.render.resolution_x, sc.render.resolution_y
        M = np.array(cam.matrix_world.inverted())
        k = 1 / math.tan(cam.data.angle_x / 2)
        D, out = self.D, []
        sets = [D[f"skin{i}"] for i, _ in self.bodies] + ([D["balls"]] if self.balls else []) + ([D["fluid"]] if self.fluid else []) + \
               ([D["hair"][:, :, ::2].reshape(self.frames, -1, 3)] if self.hair else [])
        move = self.move
        for f in range(self.frames):
            P = [s[f] for s in sets]
            loose = sum(len(q) for q in P)                   # points of things; after them the corners of moving shapes
            for i in move:
                b = self.reach[i]
                P.append(D["pos"][f][i] + np.array([[x, y, z] for x in (-b, b) for y in (-b, b) for z in (-b, b)]))
            P = np.vstack(P).astype(float)
            shape = np.tile(np.arange(len(P)) >= loose, 3)
            t = np.clip(P[:, 2:3], 0, None)
            P = np.vstack([P, np.hstack([P[:, :2] + t * (.75, .65), 0 * t]), np.hstack([P[:, :2] - t * (0, .3), 0 * t])])
            C4 = P @ M[:3, :3].T + M[:3, 3]
            u = .5 + .5 * k * C4[:, 0] / -C4[:, 2]
            v = .5 + .5 * k * C4[:, 1] / -C4[:, 2] * W / H
            m = np.where(shape, 1.5, .05)                    # a rod that leaves the picture must be drawn up to the edge
            ok = (u > -m) & (u < 1 + m) & (v > -m) & (v < 1 + m)
            if not ok.any():
                out.append([.45, .55, .0, .1])
                continue
            u, v = u[ok], v[ok]
            q = [u.min() - .03, u.max() + .03, v.min() - .05, v.max() + .05]
            out.append([math.floor(max(0, q[0]) * W / 16) * 16 / W, min(1, math.ceil(q[1] * W / 16) * 16 / W),
                        math.floor(max(0, q[2]) * H / 8) * 8 / H, min(1, math.ceil(q[3] * H / 8) * 8 / H)])
        return out

    def update(self, f):
        D = self.D
        for ob in [o for _, o in self.bodies] + [self.balls, self.hair, self.fluid] + [o for i, o in self.prims if i in self.move]:
            if ob:                                           # frame -1 = the empty stage
                ob.hide_render = f < 0
                for c in ob.children:
                    c.hide_render = f < 0 or c.name.startswith("Cylinder")
        if f < 0:
            f = 0
            self.first = 0
            for i, ob in self.prims:
                ob.location = D["pos"][0][i]
                ob.rotation_quaternion = Matrix(D["rot"][0][i].tolist()).to_quaternion()
            self.crop(0)
            self.first = -1
            return
        for i, ob in self.prims:
            ob.location = D["pos"][f][i]
            ob.rotation_quaternion = Matrix(D["rot"][f][i].tolist()).to_quaternion()
        for i, ob in self.bodies:
            ob.data.vertices.foreach_set("co", D[f"skin{i}"][f].ravel())
            ob.data.update()
        if self.balls:
            self.balls.data.vertices.foreach_set("co", D["balls"][f].ravel())
            self.balls.data.update()
        if self.fluid:
            self.fluid.data.vertices.foreach_set("co", D["fluid"][f].ravel())
            self.fluid.data.update()
        if self.hair:
            self.hair.data.attributes["position"].data.foreach_set("vector", D["hair"][f].ravel())
            self.hair.data.update_tag()
        bpy.context.view_layer.update()
        self.crop(f)

    def crop(self, f):
        """the camera stands still: only the part of the picture where something moves is drawn again.
        info["boxes"][frame] = where it goes on the empty stage (whole picture for the first frame)"""
        r = bpy.context.scene.render
        r.use_border = r.use_crop_to_border = bool(self.stage) and f != self.first
        if not r.use_border:
            return
        # Blender cuts the pixel numbers off (1007.99 -> 1007): half a pixel more gives exactly the wanted ones
        W, H = r.resolution_x, r.resolution_y
        r.border_min_x, r.border_max_x, r.border_min_y, r.border_max_y = [min(1, (round(v * q) + .5) / q) if v > 0 else 0 for v, q in zip(self.boxes[f], (W, W, H, H))]


def build(job):
    return Lab(job)
