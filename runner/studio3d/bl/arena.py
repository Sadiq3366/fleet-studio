"""Challenge scenes as real 3D: a standing arena in the studio, glossy balls, blocks with depth, steel machines, coins with pictures.
job: scene = json, sim = npz (written by sims/solid.py), studio (name in lab.LOOKS), orbit (0..1 phase), tall. 1 unit there = 2 mm here."""
import json
import math
import os

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.geometry import tessellate_polygon

import common as C
import lab

U = .002


def lin(c):
    c = np.asarray(c, np.float64) / 255
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def paint(name, rough=.25, coat=.6, metal=0.0, glow=0.0):
    """colour from the "col" attribute of the points / corners"""
    m = C.mat(name, (.8, .8, .8), metal, rough, coat)
    a = C.node(m, "ShaderNodeAttribute")
    a.attribute_name = "col"
    b = C.bsdf(m)
    C.link(m, a.outputs["Color"], b.inputs["Base Color"])
    if glow:
        C.link(m, a.outputs["Color"], b.inputs["Emission Color"])
        b.inputs["Emission Strength"].default_value = glow
    return m


def picture(name, path, alpha=False, glow=.55):
    """a picture that keeps its own colours in the studio light"""
    m = C.mat(name, rough=.45)
    t = C.node(m, "ShaderNodeTexImage")
    t.image = bpy.data.images.load(path)
    b = C.bsdf(m)
    if alpha:                                                # a coin: the picture on a white face
        x = C.node(m, "ShaderNodeMix", data_type="RGBA")
        x.inputs[6].default_value = (.86, .87, .90, 1)
        C.link(m, t.outputs["Alpha"], x.inputs[0])
        C.link(m, t.outputs["Color"], x.inputs[7])
        out = x.outputs[2]
    else:
        out = t.outputs["Color"]
    C.link(m, out, b.inputs["Base Color"])
    C.link(m, out, b.inputs["Emission Color"])
    b.inputs["Emission Strength"].default_value = glow
    return m


class Heap:
    """one mesh that gets new corners, faces and colours in every picture"""
    def __init__(self, name, material):
        self.me = bpy.data.meshes.new(name)
        self.ob = C.link_obj(bpy.data.objects.new(name, self.me))
        self.me.materials.append(material)

    def fill(self, V, F, col, smooth=True):
        me = self.me
        me.clear_geometry()
        if not len(F):
            return
        n, k = F.shape
        me.vertices.add(len(V))
        me.vertices.foreach_set("co", V.astype(np.float32).ravel())
        me.loops.add(n * k)
        me.loops.foreach_set("vertex_index", F.astype(np.int32).ravel())
        me.polygons.add(n)
        me.polygons.foreach_set("loop_start", np.arange(0, n * k, k, dtype=np.int32))
        me.polygons.foreach_set("use_smooth", np.full(n, smooth))
        a = me.attributes.new("col", "FLOAT_COLOR", "POINT")
        a.data.foreach_set("color", np.column_stack([col, np.ones(len(col))]).astype(np.float32).ravel())
        me.update(calc_edges=True)


def w(x, y, z=0.0):
    """arena units (y down, z to the camera) -> studio"""
    return np.stack(np.broadcast_arrays(np.asarray(x) * U, -np.asarray(z) * U, -np.asarray(y) * U), -1)


# a block with a bevelled front: back square, side square, smaller front square
_c = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)], float) * .5
BLOCK = np.vstack([np.column_stack([_c * q, np.full(4, z)]) for q, z in ((.95, -.5), (.95, .36), (.78, .5))])
BLOCK_F = np.array([(a + i, a + (i + 1) % 4, a + 4 + (i + 1) % 4, a + 4 + i) for a in (0, 4) for i in range(4)] + [(8, 9, 10, 11)])


def blocks(T, col):
    """T: x, y, z, size, angle"""
    n, k = len(T), len(BLOCK)
    s, a = T[:, 3:4], T[:, 4:5]
    bx, by, bz = BLOCK.T
    spin = np.abs(a) > .001
    x = bx * np.cos(a) - by * np.sin(a)
    y = bx * np.sin(a) + by * np.cos(a)
    z = np.where(spin, bz * np.cos(a * .7) + bx * np.sin(a * .7), bz)
    V = w(T[:, :1] + x * s, T[:, 1:2] + y * s, T[:, 2:3] + 14 + z * np.minimum(s, 30) * 1.25)
    return V.reshape(-1, 3), (BLOCK_F[None] + np.arange(n)[:, None, None] * k).reshape(-1, 4), np.repeat(col, k, 0)


def rods(T, col, side=14, cap=4):
    """T: x1 y1 x2 y2 radius: round rods with round ends"""
    n = len(T)
    p, q, r = T[:, :2], T[:, 2:4], T[:, 4]
    d = q - p
    L = np.hypot(*d.T)
    d = np.where(L[:, None] > 1e-6, d / np.maximum(L, 1e-6)[:, None], (1.0, 0.0))
    e = np.stack([-d[:, 1], d[:, 0]], 1)
    t = np.linspace(0, math.pi / 2 - .02, cap)
    along = np.concatenate([-np.sin(t[::-1]), np.sin(t)])    # rings: first end, second end
    rad = np.concatenate([np.cos(t[::-1]), np.cos(t)])
    end = np.concatenate([np.zeros(cap), np.ones(cap)])
    g = np.arange(side) * 2 * math.pi / side
    m = 2 * cap
    base = p[:, None] + d[:, None] * (L[:, None] * end + r[:, None] * along)[..., None]
    X = base[:, :, None] + e[:, None, None] * (r[:, None, None] * rad[:, None] * np.cos(g))[..., None]
    Z = 20 + r[:, None, None] * rad[:, None] * np.sin(g) * np.minimum(1, 30 / np.maximum(r, 1))[:, None, None]
    V = w(X[..., 0], X[..., 1], Z).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(m - 1), np.arange(side), indexing="ij")
    F = np.stack([i * side + j, i * side + (j + 1) % side, (i + 1) * side + (j + 1) % side, (i + 1) * side + j], -1).reshape(-1, 4)
    return V, (F[None] + np.arange(n)[:, None, None] * m * side).reshape(-1, 4), np.repeat(col, m * side, 0)


def flat(name, pts, z, m, uv=None):
    tri = tessellate_polygon([[Vector((x, y, 0)) for x, y in pts]])
    ob = C.mesh_obj(name, [tuple(v) for v in w(np.array(pts)[:, 0], np.array(pts)[:, 1], z)], [tuple(t) for t in tri], m, False)
    if uv:
        x0, y0, x1, y1 = uv
        lay = ob.data.uv_layers.new()
        q = [pts[ob.data.loops[i].vertex_index] for i in range(len(ob.data.loops))]
        lay.data.foreach_set("uv", [v for x, y in q for v in ((x - x0) / (x1 - x0), 1 - (y - y0) / (y1 - y0))])
    return ob


def frame(pts, m, width=17, back=-30, front=44, bevel=5):
    """the wall: an outline with thickness and depth, soft front edges"""
    p = np.asarray(pts, float)
    keep = [0]
    for i in range(1, len(p)):
        if np.hypot(*(p[i] - p[keep[-1]])) > 2:
            keep.append(i)
    p = p[keep]
    if np.hypot(*(p[0] - p[-1])) < 2:
        p = p[:-1]
    a, b = p - np.roll(p, 1, 0), np.roll(p, -1, 0) - p
    na, nb = (np.stack([v[:, 1], -v[:, 0]], 1) / np.hypot(*v.T)[:, None] for v in (a, b))
    area = np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
    N = (na + nb) * (1 if area > 0 else -1)
    N /= np.maximum(.5, (N ** 2).sum(1) / 2)[:, None]        # corners keep the same thickness
    prof = [(0, back), (0, front - bevel), (bevel * .3, front - bevel * .3), (bevel, front), (width - bevel, front), (width - bevel * .3, front - bevel * .3), (width, front - bevel), (width, back)]
    V = np.vstack([w(*(p + N * o).T, z) for o, z in prof])
    n, k = len(p), len(prof)
    F = [(i * n + j, i * n + (j + 1) % n, ((i + 1) % k) * n + (j + 1) % n, ((i + 1) % k) * n + j) for i in range(k) for j in range(n)]
    ob = C.mesh_obj("frame", [tuple(v) for v in V], F, m, True)
    s = ob.modifiers.new("n", "EDGE_SPLIT")
    s.split_angle = math.radians(40)
    return ob


class Arena:
    def __init__(self, job):
        with open(job["scene"], encoding="utf-8") as f:
            S = json.load(f)
        stem = os.path.splitext(job["scene"])[0]
        D = np.load(job["sim"], allow_pickle=False)
        self.D = {k: D[k] for k in D.files}
        self.S, self.job, self.frames, self.info = S, job, S["frames"], {}
        self.look = lab.LOOK[0] = job.get("studio") or "beige"
        eng, sc = job["engine"], bpy.context.scene
        if eng == "CYCLES":
            cy = sc.cycles
            C.sa(cy, "adaptive_threshold", .08)
            C.sa(cy, "adaptive_min_samples", 4)
            cy.max_bounces, cy.diffuse_bounces, cy.glossy_bounces, cy.transmission_bounces = 2, 1, 1, 0
            C.sa(cy, "denoising_prefilter", job.get("prefilter", "FAST"))
            C.sa(cy, "denoising_quality", job.get("quality", "BALANCED"))
            if not job.get("tall") and not job.get("whole"):     # the panel covers the left side: it is not drawn
                r = sc.render
                r.use_border, r.use_crop_to_border = True, False
                r.border_min_x, r.border_max_x, r.border_min_y, r.border_max_y = 600 / 1920, 1, 0, 1
        # camera: the arena sits right of the middle, the panel gets the left side
        self.tall = bool(job.get("tall"))
        self.cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
        C.link_obj(self.cam)
        sc.camera = self.cam
        self.cam.data.sensor_fit = "HORIZONTAL"
        x0, y0, x1, y1 = S["box"]
        W, H = sc.render.resolution_x, sc.render.resolution_y
        self.dist = 7.0
        if job.get("panel"):                                 # one of the three thumbnail pictures: the arena below the words
            view = (max(-x0, x1) * 2 + 74) * U
            self.cam.data.shift_y = .06 * H / W
        elif self.tall:
            view = max((max(-x0, x1) * 2 + 130) * U, 1180 * U * W / H * .9)
            self.cam.data.shift_y = -.05 * H / W
        else:
            view = max(1130, (max(-x0, x1) * 2 + 90) / (1310 / 1920) * 9 / 16) * U * W / H
            self.cam.data.shift_x = -(1258 - 960) / 1920
        self.cam.data.angle_x = 2 * math.atan(view / 2 / self.dist)
        self.place(0)
        self.cam["dist"] = self.dist
        lab.studio_light()
        self.wall()
        dark = self.look in ("night", "graphite")
        for loc, e, size, col in (((-3.4, -4.6, 4.2), 520 if dark else 430, 1.8, (1, .96, .90)), ((3.8, -3.0, 1.6), 130, 2.6, (.86, .92, 1))):
            d = bpy.data.lights.new("key", "AREA")
            d.energy, d.size, d.color = e, size, col
            k = C.link_obj(bpy.data.objects.new("key", d))
            k.location = loc
            k.rotation_euler = (Vector((0, 0, 0)) - k.location).to_track_quat("-Z", "Y").to_euler()
        pts = [tuple(p) for p in S["wall"]]
        slate = C.mat("slate", tuple(lin((36, 40, 54))), 0, .42, .15)
        if S["danger"]:
            slate = C.mat("danger", tuple(lin((150, 16, 26))), 0, .5)
        flat("back", pts, -26, slate)
        if not S["open"]:
            e = lin(S["edge"])
            frame(pts, C.mat("wall", tuple(e * .9 + .02), .25, .22, 1.0))
        self.pic = None
        if S["pic"]:
            self.pic = flat("picture", pts, 0, picture("picture", stem + S["pic"]), S["box"])
            self.pic.location.y = 22 * U
            self.pic.hide_render = not S["behind"]
        # balls: real round points
        self.pts = bpy.data.meshes.new("balls")
        self.balls = C.link_obj(bpy.data.objects.new("balls", self.pts))
        g = bpy.data.node_groups.new("balls", "GeometryNodeTree")
        g.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        g.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        a, m, r, s, o = (g.nodes.new(k) for k in ("NodeGroupInput", "GeometryNodeMeshToPoints", "GeometryNodeInputNamedAttribute", "GeometryNodeSetMaterial", "NodeGroupOutput"))
        r.data_type = "FLOAT"
        r.inputs["Name"].default_value = "rad"
        s.inputs["Material"].default_value = paint("ball", .22, .8)
        g.links.new(a.outputs[0], m.inputs[0])
        g.links.new(r.outputs[0], m.inputs["Radius"])
        g.links.new(m.outputs[0], s.inputs[0])
        g.links.new(s.outputs[0], o.inputs[0])
        self.balls.modifiers.new("balls", "NODES").node_group = g
        self.tiles = Heap("tiles", paint("tile", .28, .5))
        self.rods = Heap("rods", paint("rod", .2, 1.0, .35))
        self.beams = Heap("beams", paint("beam", .4, 0, 0, 1.3))
        self.discs = Heap("discs", paint("disc", .6, 0))
        self.tex = [picture(f"t{i}", stem + t, True, .35) for i, t in enumerate(S["tex"])]
        self.rim = {}
        self.coins = []

    def place(self, f):
        """the camera swings slowly: depth without losing the picture"""
        if self.job.get("panel"):
            f = 0
        u = f / max(1, self.frames) + self.job.get("orbit", 0)
        a = math.radians(15) * math.sin(2 * math.pi * u * .8)
        e = math.radians(7 + 5 * math.sin(2 * math.pi * u * .6 + 1))
        d = self.dist * (1 - .02 * math.sin(math.pi * f / max(1, self.frames)))
        self.cam.location = Vector((d * math.sin(a) * math.cos(e), -d * math.cos(a) * math.cos(e), d * math.sin(e)))
        self.cam.rotation_euler = (-self.cam.location).to_track_quat("-Z", "Y").to_euler()

    def wall(self):
        """the studio behind the arena and a soft shadow on it"""
        hi, lo, power = lab.LOOKS[self.look][:3]
        W, H = 256, 144
        x, y = np.meshgrid(np.linspace(-1, 1, W), np.linspace(-1, 1, H))
        k = (.62 + .06 * y - .34 * np.hypot(x * .8, y) ** 2) * power
        c = np.array(hi) ** 1.7                              # deeper than in the lab look: the arena stands in front of it
        im = k[..., None] * c
        img = bpy.data.images.new("bg", W, H, float_buffer=True)
        img.pixels.foreach_set(np.dstack([im, np.ones((H, W))]).astype(np.float32).ravel())
        img.pack()
        m = C.mat("bg", rough=.9)
        t = C.node(m, "ShaderNodeTexImage")
        t.image = img
        b = C.bsdf(m)
        C.link(m, t.outputs[0], b.inputs["Base Color"])
        C.link(m, t.outputs[0], b.inputs["Emission Color"])
        b.inputs["Emission Strength"].default_value = .38
        ob = C.mesh_obj("bg", [(-6, .62, -4), (6, .62, -4), (6, .62, 4), (-6, .62, 4)], [(0, 1, 2, 3)], m, False)
        ob.data.uv_layers.new().data.foreach_set("uv", [0, 0, 1, 0, 1, 1, 0, 1])

    def rows(self, k, f):
        a, b = self.D[k + "_at"][f:f + 2]
        return self.D[k][a:b].astype(np.float64) / 16, lin(self.D[k + "_c"][a:b])

    def coin(self, n, t, col, badge):
        while len(self.coins) <= n:
            i = len(self.coins)
            ob = lab.revolve(f"coin{i}", [(.0005, -.05), (.47, -.05), (.5, -.02), (.5, .02), (.47, .05), (.0005, .05)], C.mat(f"r{i}", (1, 1, 1), .1, .25, 1.0), 48, False)
            face = C.mesh_obj(f"face{i}", [(.455 * math.cos(a), .455 * math.sin(a), .0535) for a in np.arange(48) * math.pi / 24], [tuple(range(48))], self.tex[0], False)
            uv = face.data.uv_layers.new()
            uv.data.foreach_set("uv", [v for a in np.arange(48) * math.pi / 24 for v in (.5 + .5 * 1.08 * math.cos(a), .5 + .5 * 1.08 * math.sin(a))])
            face.parent = ob
            self.coins.append((ob, face))
        ob, face = self.coins[n]
        face.data.materials[0] = self.tex[int(t[0])]
        C.bsdf(ob.data.materials[0]).inputs["Base Color"].default_value = (*col, 1)
        d = t[4] * U
        ob.matrix_world = Matrix.Translation(Vector(w(t[1], t[2], t[3] + 14 + .05 * t[4]))) @ Matrix.Rotation(math.pi / 2, 4, "X") @ Matrix.Rotation(-t[5], 4, "Z") @ Matrix.Diagonal((d, d, d * (1.6 if t[4] < 160 else .8), 1))
        ob.hide_render = face.hide_render = False

    def update(self, f):
        self.place(f)
        T, col = self.rows("ball", f)
        me = self.pts
        me.clear_geometry()
        me.vertices.add(len(T))
        if len(T):
            me.vertices.foreach_set("co", w(T[:, 0], T[:, 1], 6).astype(np.float32).ravel())
            me.attributes.new("rad", "FLOAT", "POINT").data.foreach_set("value", (T[:, 2] * U * .97).astype(np.float32))
            me.attributes.new("col", "FLOAT_COLOR", "POINT").data.foreach_set("color", np.column_stack([col, np.ones(len(col))]).astype(np.float32).ravel())
        me.update()
        T, col = self.rows("tile", f)
        self.tiles.fill(*blocks(T, col), smooth=False)
        T, col = self.rows("rod", f)
        g = T[:, 5] > .5 if len(T) else np.zeros(0, bool)
        self.rods.fill(*rods(T[~g], col[~g]))
        self.beams.fill(*rods(T[g], col[g]))
        T, col = self.rows("disc", f)
        if len(T):
            a = np.arange(64) * math.pi / 32
            V = w(T[:, :1] + T[:, 2:3] * np.cos(a), T[:, 1:2] + T[:, 2:3] * np.sin(a), -26 + 2 * T[:, 3:4]).reshape(-1, 3)
            self.discs.fill(V, np.arange(64 * len(T)).reshape(-1, 64), np.repeat(col, 64, 0), False)
        else:
            self.discs.fill(np.zeros((0, 3)), np.zeros((0, 4), int), np.zeros((0, 3)))
        T, col = self.rows("coin", f)
        for n in range(len(self.coins)):
            for o in self.coins[n]:
                o.hide_render = True
        for n, (t, c) in enumerate(zip(T, col)):
            self.coin(n, t, c, t[6] > .5)
        if self.pic and not self.S["behind"]:
            p = float(self.D["pic"][f])                      # the clean picture comes forward through the balls
            self.pic.hide_render = p <= 0
            self.pic.location.y = (24 - 52 * p) * U
        bpy.context.view_layer.update()


def build(job):
    return Arena(job)
