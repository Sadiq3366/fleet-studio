"""Blender helpers shared by every 3D category (runs inside Blender 4.2+/5.x).

Render setup (Cycles in the cloud, EEVEE on a PC with a GPU), AgX colour management, physically based materials,
lights, sky, fast keyframing of thousands of frames, and the camera director (shots, smoothing, depth of field).
"""
import math

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector


def hsv(h, s=0.85, v=1.0):
    import colorsys
    return tuple(float(c) for c in colorsys.hsv_to_rgb(h % 1.0, s, v))


def sa(obj, name, value):
    """set an attribute if this Blender version has it (APIs moved between 4.x and 5.x)."""
    try:
        setattr(obj, name, value)
        return True
    except (AttributeError, TypeError, ValueError):
        return False


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    try:
        bpy.ops.preferences.addon_enable(module="cycles")
    except Exception:                                    # noqa: BLE001
        pass


def setup_render(job):
    sc = bpy.context.scene
    r = sc.render
    W, H = job["res"]
    r.resolution_x, r.resolution_y, r.resolution_percentage = int(W), int(H), 100
    r.fps = int(job["fps"])
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGB"
    r.image_settings.color_depth = "8"
    r.film_transparent = False
    engine = job.get("engine", "CYCLES")
    if engine == "EEVEE":
        r.engine = "BLENDER_EEVEE"
        ee = sc.eevee
        sa(ee, "taa_render_samples", int(job.get("samples", 48)))
        sa(ee, "use_raytracing", True)
        sa(ee, "ray_tracing_method", "SCREEN")
        sa(ee, "use_shadows", True)
        sa(ee, "shadow_ray_count", 2)
        sa(ee, "shadow_step_count", 8)
        sa(ee, "use_volumetric_shadows", True)
        sa(ee, "volumetric_tile_size", "4")
        sa(ee, "use_gtao", True)
        sa(ee, "fast_gi_method", "GLOBAL_ILLUMINATION")
        try:
            ee.ray_tracing_options.resolution_scale = "2"
            ee.ray_tracing_options.use_denoise = True
        except Exception:                                # noqa: BLE001
            pass
    else:
        r.engine = "CYCLES"
        cy = sc.cycles
        cy.device = "CPU"
        cy.samples = int(job.get("samples", 32))
        sa(cy, "use_adaptive_sampling", True)
        sa(cy, "adaptive_threshold", 0.03)
        cy.use_denoising = True
        sa(cy, "denoiser", "OPENIMAGEDENOISE")
        sa(cy, "denoising_input_passes", "RGB_ALBEDO_NORMAL")
        sa(cy, "denoising_prefilter", "ACCURATE")
        cy.max_bounces = 8
        cy.diffuse_bounces = 2
        cy.glossy_bounces = 4
        cy.transmission_bounces = 8
        cy.volume_bounces = 0
        cy.transparent_max_bounces = 8
        sa(cy, "caustics_reflective", False)
        sa(cy, "caustics_refractive", False)
        sa(cy, "sample_clamp_indirect", 8.0)
        sa(cy, "blur_glossy", 1.0)
        sa(cy, "volume_step_rate", float(job.get("volume_step_rate", 2.0)))
        sa(r, "use_persistent_data", True)
        sa(cy, "use_auto_tile", False)
        sa(cy, "filter_width", 1.15)                     # sharper pixels than the 1.5 default
        sa(r, "filter_size", 1.15)
    r.use_motion_blur = bool(job.get("motion_blur", True))
    sa(r, "motion_blur_shutter", float(job.get("shutter", 0.22)))   # a touch of blur, details stay crisp
    vs = sc.view_settings
    try:
        vs.view_transform = "AgX"
        vs.look = job.get("look", "AgX - Medium High Contrast")
    except Exception:                                    # noqa: BLE001
        sa(vs, "view_transform", "Filmic")
    vs.exposure = float(job.get("exposure", 0.0))
    sc.frame_start = 1
    sc.frame_end = int(job.get("frames", 1))
    return sc


# ---------------------------------------------------------------- materials
def mat(name, color=(0.8, 0.8, 0.8), metallic=0.0, rough=0.4, coat=0.0, transmission=0.0, ior=1.45,
        emission=None, strength=0.0, alpha=1.0, spec=0.5):
    m = bpy.data.materials.new(name)
    sa(m, "use_nodes", True)
    b = m.node_tree.nodes.get("Principled BSDF")
    i = b.inputs
    i["Base Color"].default_value = (*color, 1)
    i["Metallic"].default_value = metallic
    i["Roughness"].default_value = rough
    i["IOR"].default_value = ior
    i["Coat Weight"].default_value = coat
    i["Coat Roughness"].default_value = 0.03
    i["Transmission Weight"].default_value = transmission
    i["Specular IOR Level"].default_value = spec
    if emission is not None:
        i["Emission Color"].default_value = (*emission, 1)
        i["Emission Strength"].default_value = strength
    if alpha < 1:
        i["Alpha"].default_value = alpha
        sa(m, "blend_method", "BLEND")
        sa(m, "surface_render_method", "BLENDED")
    return m


def node(m, kind, loc=(0, 0), **props):
    n = m.node_tree.nodes.new(kind)
    n.location = loc
    for k, v in props.items():
        sa(n, k, v)
    return n


def link(m, a, b):
    m.node_tree.links.new(a, b)


def bsdf(m):
    return m.node_tree.nodes.get("Principled BSDF")


def emission_mat(name, color, strength):
    m = bpy.data.materials.new(name)
    sa(m, "use_nodes", True)
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    e = nt.nodes.new("ShaderNodeEmission")
    e.inputs["Color"].default_value = (*color, 1)
    e.inputs["Strength"].default_value = strength
    o = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(e.outputs[0], o.inputs["Surface"])
    return m


def ramp(m, stops, loc=(0, 0)):
    """ColorRamp with [(pos, (r,g,b)), ...]"""
    return ramp_nodes(m.node_tree, stops, loc)


def ramp_nodes(nt, stops, loc=(0, 0)):
    cr = nt.nodes.new("ShaderNodeValToRGB")
    cr.location = loc
    els = cr.color_ramp.elements
    while len(els) > 1:
        els.remove(els[-1])
    els[0].position = stops[0][0]
    els[0].color = (*stops[0][1], 1)
    for p, c in stops[1:]:
        e = els.new(p)
        e.color = (*c, 1)
    return cr


# ---------------------------------------------------------------- objects
def link_obj(obj, coll=None):
    (coll or bpy.context.scene.collection).objects.link(obj)
    return obj


def mesh_obj(name, verts, faces, material=None, smooth=True):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], [tuple(f) for f in faces])
    me.update()
    if smooth:
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    ob = bpy.data.objects.new(name, me)
    if material:
        me.materials.append(material)
    return link_obj(ob)


def grid_faces(rows, cols, closed=False):
    """quad faces for a rows x cols vertex grid (row-major). closed: wrap the columns."""
    f = []
    cc = cols if closed else cols - 1
    for i in range(rows - 1):
        for j in range(cc):
            a = i * cols + j
            b = i * cols + (j + 1) % cols
            f.append((a, b, b + cols, a + cols))
    return f


def uv_sphere(name, r, material, seg=48, rings=24):
    me = bpy.data.meshes.new(name)
    import bmesh
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=seg, v_segments=rings, radius=r)
    bm.to_mesh(me)
    bm.free()
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.materials.append(material)
    return link_obj(bpy.data.objects.new(name, me))


def ico(name, r, material, sub=3):
    import bmesh
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=sub, radius=r)
    bm.to_mesh(me)
    bm.free()
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    if material:
        me.materials.append(material)
    return link_obj(bpy.data.objects.new(name, me))


def cylinder(name, r, h, material, verts=24):
    import bmesh
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=verts, radius1=r, radius2=r, depth=h)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(material)
    return link_obj(bpy.data.objects.new(name, me))


def torus_mesh(name, R, r, material, maj=48, mn=12):
    vs, fs = [], []
    for i in range(maj):
        a = 2 * math.pi * i / maj
        for j in range(mn):
            b = 2 * math.pi * j / mn
            vs.append(((R + r * math.cos(b)) * math.cos(a), (R + r * math.cos(b)) * math.sin(a), r * math.sin(b)))
    for i in range(maj):
        for j in range(mn):
            a = i * mn + j
            b = i * mn + (j + 1) % mn
            c = ((i + 1) % maj) * mn + (j + 1) % mn
            d = ((i + 1) % maj) * mn + j
            fs.append((a, b, c, d))
    me = bpy.data.meshes.new(name)
    me.from_pydata(vs, [], fs)
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.materials.append(material)
    return me


def instance(name, mesh, loc, rot=None, scale=None):
    ob = bpy.data.objects.new(name, mesh)
    ob.location = Vector(loc)
    if rot is not None:
        ob.rotation_mode = "QUATERNION"
        ob.rotation_quaternion = rot
    if scale is not None:
        ob.scale = scale
    return link_obj(ob)


def look_quat(direction, up=(0, 0, 1)):
    """quaternion that turns -Z (camera) / +Z (objects use track) towards direction."""
    return Vector(direction).to_track_quat("-Z", "Y")


def frame_quat(T, U):
    """object rotation whose local X = T (forward), Z = U (up)."""
    T = Vector(T).normalized()
    U = Vector(U).normalized()
    S = U.cross(T).normalized()
    U = T.cross(S)
    m = Matrix((T, S, U)).transposed()
    return m.to_quaternion()


# ---------------------------------------------------------------- lights / world
def sun(energy=3.5, elev=40, azim=30, color=(1, 0.96, 0.9), angle=1.5):
    ld = bpy.data.lights.new("Sun", "SUN")
    ld.energy = energy
    ld.color = color
    sa(ld, "angle", math.radians(angle))
    ob = link_obj(bpy.data.objects.new("Sun", ld))
    ob.rotation_euler = (math.radians(90 - elev), 0, math.radians(azim))
    return ob


def area(loc, target, energy, size=3.0, color=(1, 1, 1)):
    ld = bpy.data.lights.new("Area", "AREA")
    ld.energy = energy
    ld.size = size
    ld.color = color
    ob = link_obj(bpy.data.objects.new("Area", ld))
    ob.location = Vector(loc)
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y")
    return ob


def point(loc, energy, radius=0.1, color=(1, 1, 1)):
    ld = bpy.data.lights.new("Point", "POINT")
    ld.energy = energy
    sa(ld, "shadow_soft_size", radius)
    ld.color = color
    ob = link_obj(bpy.data.objects.new("Point", ld))
    ob.location = Vector(loc)
    return ob


def world_new():
    w = bpy.data.worlds.new("World")
    sa(w, "use_nodes", True)
    bpy.context.scene.world = w
    nt = w.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputWorld")
    return w, nt, out


def world_sky(sun_elev=35, sun_rot=30, strength=0.8, altitude=0, air=1.0, dust=1.0, ozone=1.0):
    w, nt, out = world_new()
    bg = nt.nodes.new("ShaderNodeBackground")
    sky = nt.nodes.new("ShaderNodeTexSky")
    for t in ("MULTIPLE_SCATTERING", "SINGLE_SCATTERING", "NISHITA", "HOSEK_WILKIE"):
        if sa(sky, "sky_type", t):
            break
    sa(sky, "sun_elevation", math.radians(sun_elev))
    sa(sky, "sun_rotation", math.radians(sun_rot))
    sa(sky, "altitude", altitude)
    sa(sky, "air_density", air)
    sa(sky, "dust_density", dust)
    sa(sky, "aerosol_density", dust)
    sa(sky, "ozone_density", ozone)
    sa(sky, "sun_disc", False)                 # the sun lamp gives the sun; a sky sun disc blows out reflections
    nt.links.new(sky.outputs[0], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = strength
    nt.links.new(bg.outputs[0], out.inputs["Surface"])
    return w


def world_gradient(top, bottom, strength=1.0):
    """studio / night backgrounds: vertical gradient on the view direction."""
    w, nt, out = world_new()
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep.inputs[0])
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = -0.2
    mr.inputs["From Max"].default_value = 0.8
    nt.links.new(sep.outputs["Z"], mr.inputs["Value"])
    mix = nt.nodes.new("ShaderNodeMix")
    sa(mix, "data_type", "RGBA")
    mix.inputs[6].default_value = (*bottom, 1)
    mix.inputs[7].default_value = (*top, 1)
    nt.links.new(mr.outputs[0], mix.inputs[0])
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = strength
    nt.links.new(mix.outputs[2], bg.inputs["Color"])
    nt.links.new(bg.outputs[0], out.inputs["Surface"])
    return w


# ---------------------------------------------------------------- animation
def _fcurves(ob, data_path, n_index, owner=None):
    owner = owner or ob
    ad = owner.animation_data or owner.animation_data_create()
    if ad.action is None:
        ad.action = bpy.data.actions.new(f"{owner.name}_act")
    act = ad.action
    owner.keyframe_insert(data_path, frame=1)
    fcs = None
    try:
        fcs = act.fcurves
    except AttributeError:
        pass
    if fcs is None or (hasattr(fcs, "__len__") and not len(fcs)):
        from bpy_extras import anim_utils
        cb = anim_utils.action_get_channelbag_for_slot(act, ad.action_slot)
        fcs = cb.fcurves
    return [fc for fc in fcs if fc.data_path == data_path]


def bake(owner, data_path, values, frame0=1, interp="LINEAR"):
    """values: (frames, k) array -> one keyframe per frame per channel (fast foreach_set)."""
    values = np.asarray(values, float)
    if values.ndim == 1:
        values = values[:, None]
    n, k = values.shape
    fcs = _fcurves(owner, data_path, k)
    frames = np.arange(frame0, frame0 + n, dtype=float)
    ival = {"CONSTANT": 0, "LINEAR": 1, "BEZIER": 2}[interp]
    for fc in fcs:
        j = fc.array_index
        kp = fc.keyframe_points
        if len(kp) < n:
            kp.add(n - len(kp))
        co = np.empty(2 * n)
        co[0::2] = frames
        co[1::2] = values[:, j]
        kp.foreach_set("co", co)
        kp.foreach_set("interpolation", [ival] * n)
        fc.update()


# ---------------------------------------------------------------- camera director
def make_camera(lens=35, sensor=36):
    cd = bpy.data.cameras.new("Camera")
    cd.lens = lens
    cd.sensor_width = sensor
    cd.clip_start = 0.02
    cd.clip_end = 5000
    ob = link_obj(bpy.data.objects.new("Camera", cd))
    bpy.context.scene.camera = ob
    ob.rotation_mode = "QUATERNION"
    return ob


def smooth(arr, cuts, alpha):
    """exponential smoothing forwards + backwards, restarting at every cut (hard cuts stay hard)."""
    arr = np.asarray(arr, float).copy()
    bounds = [0] + sorted(set(cuts)) + [len(arr)]
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a < 2:
            continue
        seg = arr[a:b]
        for k in range(1, len(seg)):
            seg[k] = seg[k - 1] + alpha * (seg[k] - seg[k - 1])
        for k in range(len(seg) - 2, -1, -1):
            seg[k] = seg[k + 1] + alpha * (seg[k] - seg[k + 1])
        arr[a:b] = seg
    return arr


def bake_camera(cam, pos, target, lens, fstop, cuts, alpha=0.08, dof=True, roll=None, tgt_alpha=None, smoothed=False):
    if not smoothed:
        pos = smooth(pos, cuts, alpha)
        target = smooth(target, cuts, tgt_alpha or alpha * 1.4)
    n = len(pos)
    quats = np.zeros((n, 4))
    for f in range(n):
        q = (Vector(target[f]) - Vector(pos[f])).to_track_quat("-Z", "Y")
        if roll is not None and roll[f]:
            q = q @ Quaternion((0, 0, 1), roll[f])
        if f and np.dot(quats[f - 1], q) < 0:
            q = -q
        quats[f] = q
    bake(cam, "location", pos)
    bake(cam, "rotation_quaternion", quats)
    cd = cam.data
    bake(cd, "lens", np.asarray(lens, float), interp="LINEAR")
    if dof:
        cd.dof.use_dof = True
        focus = np.linalg.norm(target - pos, axis=1)
        bake(cd, "dof.focus_distance", focus)
        bake(cd, "dof.aperture_fstop", np.asarray(fstop, float))
    return pos, target
