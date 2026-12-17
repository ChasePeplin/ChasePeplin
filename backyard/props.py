"""Procedural outdoor props for the backyard scene (Blender 5.3, Cycles).

Units are metres, Z up, front faces -Y. Every make_* function builds its geometry
under a root Empty at the ground-contact centre and returns that root; place it
with root.location / root.rotation_euler. Materials are procedural Principled
BSDFs named prop_<name>, created once and reused by name.

Run `python props.py` to render backyard/previews/props_day.png and props_dusk.png.
"""

import math
import os
import random
import warnings

import bpy
import bmesh
from mathutils import Matrix, Vector

TAU = 2.0 * math.pi
BEVEL = 0.004  # 4 mm edge radius so hard edges catch light
HERE = os.path.dirname(os.path.abspath(__file__))


# --------------------------------------------------------------------------- #
# Materials
# --------------------------------------------------------------------------- #

def _material(name, color, roughness=0.5, metallic=0.0, tex=None, bump=0.0,
              transmission=0.0, ior=1.45, emission=None, emission_strength=0.0):
    """Get-or-create a procedural Principled material named prop_<name>.

    tex: None, or (kind, colour_b, scale) with kind "noise" or "wood". The texture
    mixes `color` and `colour_b` through a colour ramp; bump adds surface relief.
    """
    full = name if name.startswith("prop_") else "prop_" + name
    mat = bpy.data.materials.get(full)
    if mat is not None:
        return mat
    mat = bpy.data.materials.new(full)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    bsdf = nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if transmission:
        bsdf.inputs["Transmission Weight"].default_value = transmission
        bsdf.inputs["IOR"].default_value = ior
    if emission is not None:
        bsdf.inputs["Emission Color"].default_value = (*emission, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    if tex is not None:
        kind, color_b, scale = tex
        if kind == "wood":
            src = nodes.new("ShaderNodeTexWave")
            src.wave_type = "BANDS"
            src.bands_direction = "X"
            src.inputs["Scale"].default_value = scale
            src.inputs["Distortion"].default_value = 8.0
            src.inputs["Detail"].default_value = 3.0
        else:
            src = nodes.new("ShaderNodeTexNoise")
            src.inputs["Scale"].default_value = scale
            src.inputs["Detail"].default_value = 8.0
        ramp = nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].color = (*color, 1.0)
        ramp.color_ramp.elements[1].color = (*color_b, 1.0)
        links.new(src.outputs["Fac"], ramp.inputs["Fac"])
        links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
        if bump:
            b = nodes.new("ShaderNodeBump")
            b.inputs["Strength"].default_value = bump
            b.inputs["Distance"].default_value = 0.01
            links.new(src.outputs["Fac"], b.inputs["Height"])
            links.new(b.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def _paint(color):
    name = "paint_" + "".join("%02x" % int(round(c * 255)) for c in color)
    mat = _material(name, color, roughness=0.65)
    # Matte composite: low specular so dark paint does not mirror the sky at grazing angles.
    mat.node_tree.nodes["Principled BSDF"].inputs["Specular IOR Level"].default_value = 0.3
    return mat


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #

def _link(ob):
    bpy.context.scene.collection.objects.link(ob)
    return ob


def _root(name):
    ob = bpy.data.objects.new(name, None)
    ob.empty_display_type = "PLAIN_AXES"
    ob.empty_display_size = 0.15
    return _link(ob)


def _group(name, parent, loc=(0.0, 0.0, 0.0), rz=0.0):
    ob = bpy.data.objects.new(name, None)
    ob.empty_display_type = "PLAIN_AXES"
    ob.empty_display_size = 0.1
    _link(ob)
    ob.parent = parent
    ob.location = loc
    ob.rotation_euler = (0.0, 0.0, rz)
    return ob


def _frame(x_axis, y_axis):
    """Rotation whose columns are x, y and z = x cross y (right-handed)."""
    x = Vector(x_axis).normalized()
    y = Vector(y_axis).normalized()
    z = x.cross(y).normalized()
    return Matrix(((x.x, y.x, z.x), (x.y, y.y, z.y), (x.z, y.z, z.z))).to_4x4()


def _frame_from_z(z_axis):
    z = Vector(z_axis).normalized()
    hint = Vector((1.0, 0.0, 0.0))
    if abs(z.dot(hint)) > 0.9:
        hint = Vector((0.0, 1.0, 0.0))
    x = (hint - z * hint.dot(z)).normalized()
    return _frame(x, z.cross(x))


class _Parts:
    """Collects bmesh geometry per material; flush() turns each into one object."""

    def __init__(self, root, tag):
        self.root = root
        self.tag = tag
        self.bms = {}

    def _bm(self, mat):
        if mat.name not in self.bms:
            self.bms[mat.name] = (mat, bmesh.new())
        return self.bms[mat.name][1]

    def box(self, mat, center, x_axis, y_axis, half):
        """Box with half-extents `half` along x_axis, y_axis, and their cross product."""
        bm = self._bm(mat)
        geo = bmesh.ops.create_cube(bm, size=1.0)
        m = (Matrix.Translation(center) @ _frame(x_axis, y_axis)
             @ Matrix.Diagonal((2 * half[0], 2 * half[1], 2 * half[2], 1.0)))
        bmesh.ops.transform(bm, matrix=m, verts=geo["verts"])

    def beam(self, mat, p0, p1, width, depth):
        """Straight member from p0 to p1 (width along X, depth in the plane of the beam)."""
        p0, p1 = Vector(p0), Vector(p1)
        d = p1 - p0
        self.box(mat, (p0 + p1) / 2.0, (1, 0, 0), d, (width / 2, d.length / 2, depth / 2))

    def cyl(self, mat, center, axis, radius, length, segs=16):
        bm = self._bm(mat)
        geo = bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segs,
                                    radius1=radius, radius2=radius, depth=length)
        m = Matrix.Translation(center) @ _frame_from_z(axis)
        bmesh.ops.transform(bm, matrix=m, verts=geo["verts"])

    def sphere(self, mat, center, radius, scale=(1.0, 1.0, 1.0), segs=16, rings=10):
        bm = self._bm(mat)
        geo = bmesh.ops.create_uvsphere(bm, u_segments=segs, v_segments=rings, radius=1.0)
        m = Matrix.Translation(center) @ Matrix.Diagonal(
            (radius * scale[0], radius * scale[1], radius * scale[2], 1.0))
        bmesh.ops.transform(bm, matrix=m, verts=geo["verts"])

    def blob(self, mat, center, radius, rng, squash=(1.0, 1.0, 0.8)):
        """Irregular rock: jittered icosphere."""
        bm = self._bm(mat)
        geo = bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.5)
        for v in geo["verts"]:
            v.co *= 1.0 + rng.uniform(-0.22, 0.22)
        m = Matrix.Translation(center) @ Matrix.Diagonal(
            (2 * radius * squash[0] * rng.uniform(0.85, 1.15),
             2 * radius * squash[1] * rng.uniform(0.85, 1.15),
             2 * radius * squash[2], 1.0))
        bmesh.ops.transform(bm, matrix=m, verts=geo["verts"])

    def split_log(self, mat, center, direction, radius, length, segs=14):
        """Log along `direction` with its top (+X in local) flattened to a split face."""
        bm = self._bm(mat)
        geo = bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segs,
                                    radius1=radius, radius2=radius, depth=length)
        for v in geo["verts"]:
            if v.co.x > 0.6 * radius:
                v.co.x = 0.6 * radius
        up = Vector((0.0, 0.0, 1.0))
        d = Vector(direction).normalized()
        m = Matrix.Translation(center) @ _frame(up, d.cross(up))
        bmesh.ops.transform(bm, matrix=m, verts=geo["verts"])

    def dome(self, mat, center, radius, rise, segs=24, rings=12):
        """Upper half of an ellipsoid, base on the plane z = center.z."""
        bm = self._bm(mat)
        geo = bmesh.ops.create_uvsphere(bm, u_segments=segs, v_segments=rings, radius=1.0)
        low = [v for v in geo["verts"] if v.co.z < -1e-4]
        bmesh.ops.delete(bm, geom=low, context="VERTS")
        verts = [v for v in bm.verts if v.co.z >= -1e-4 and v not in low]
        m = Matrix.Translation(center) @ Matrix.Diagonal((radius, radius, rise, 1.0))
        bmesh.ops.transform(bm, matrix=m, verts=verts)

    def tube(self, mat, r_out, r_in, z0, z1, segs=48):
        bm = self._bm(mat)
        ov0, ov1, iv0, iv1 = [], [], [], []
        for i in range(segs):
            a = TAU * i / segs
            c, s = math.cos(a), math.sin(a)
            ov0.append(bm.verts.new((r_out * c, r_out * s, z0)))
            ov1.append(bm.verts.new((r_out * c, r_out * s, z1)))
            iv0.append(bm.verts.new((r_in * c, r_in * s, z0)))
            iv1.append(bm.verts.new((r_in * c, r_in * s, z1)))
        for i in range(segs):
            j = (i + 1) % segs
            bm.faces.new((ov0[i], ov0[j], ov1[j], ov1[i]))
            bm.faces.new((iv0[i], iv1[i], iv1[j], iv0[j]))
            bm.faces.new((ov1[i], ov1[j], iv1[j], iv1[i]))
            bm.faces.new((ov0[i], iv0[i], iv0[j], ov0[j]))

    def flush(self, prefix, bevel=True, smooth=True):
        objs = []
        for mat, bm in self.bms.values():
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
            me = bpy.data.meshes.new(f"{prefix}_{mat.name}")
            bm.to_mesh(me)
            bm.free()
            me.materials.append(mat)
            if smooth:
                me.shade_smooth()
            ob = _link(bpy.data.objects.new(f"{prefix}_{mat.name}", me))
            ob.parent = self.root
            if bevel:
                mod = ob.modifiers.new("Bevel", "BEVEL")
                mod.width = BEVEL
                mod.segments = 2
                mod.limit_method = "ANGLE"
                mod.angle_limit = math.radians(35)
            objs.append(ob)
        self.bms = {}
        return objs


def _light(name, kind, parent, loc, energy, color, radius=0.05,
           spot_deg=None, blend=0.3, rot=(0.0, 0.0, 0.0)):
    ld = bpy.data.lights.new(name, kind)
    ld.energy = energy
    ld.color = color
    ld.shadow_soft_size = radius
    if kind == "SPOT":
        ld.spot_size = math.radians(spot_deg)
        ld.spot_blend = blend
    ob = _link(bpy.data.objects.new(name, ld))
    ob.parent = parent
    ob.location = loc
    ob.rotation_euler = rot
    return ob


# --------------------------------------------------------------------------- #
# Props
# --------------------------------------------------------------------------- #

def make_fire_pit(outer_diameter=1.1, height=0.45, lit=True):
    """Three-course split-stone ring, steel liner, lava rock bed, split logs."""
    root = _root("fire_pit")
    rng = random.Random(1101)
    r_out = outer_diameter / 2.0
    wall = 0.15
    r_mid = r_out - wall / 2.0
    r_in = r_out - wall
    courses = 3
    course_h = height / courses
    gap = 0.008
    n = 14
    step = TAU / n
    stones = [
        _material("stone_split_a", (0.24, 0.22, 0.20), roughness=0.88,
                  tex=("noise", (0.30, 0.28, 0.25), 5.0), bump=0.5),
        _material("stone_split_b", (0.20, 0.19, 0.18), roughness=0.88,
                  tex=("noise", (0.26, 0.25, 0.23), 5.0), bump=0.5),
        _material("stone_split_c", (0.27, 0.25, 0.21), roughness=0.88,
                  tex=("noise", (0.34, 0.31, 0.27), 5.0), bump=0.5),
        _material("stone_split_d", (0.22, 0.21, 0.20), roughness=0.88,
                  tex=("noise", (0.29, 0.28, 0.27), 5.0), bump=0.5),
    ]
    steel = _material("steel_brushed", (0.50, 0.50, 0.52), roughness=0.38, metallic=1.0)
    rock = _material("lava_rock", (0.05, 0.045, 0.042), roughness=0.92,
                     tex=("noise", (0.10, 0.09, 0.085), 14.0), bump=0.6)
    bark = _material("bark_split", (0.10, 0.07, 0.045), roughness=0.85,
                     tex=("noise", (0.06, 0.045, 0.03), 9.0), bump=0.6)
    ember = _material("ember_hot" if lit else "ember_cold", (0.12, 0.04, 0.02), roughness=0.7,
                      emission=(1.0, 0.30, 0.05), emission_strength=6.0 if lit else 0.0)

    # Stone wall: 3 courses, running bond, individual blocks with gaps and tone variation.
    p = _Parts(root, "fire_pit")
    for c in range(courses):
        zc = c * course_h + course_h / 2.0
        offset = 0.5 if c % 2 else 0.0
        for i in range(n):
            th = (i + offset) * step
            cth, sth = math.cos(th), math.sin(th)
            jitter = rng.uniform(0.96, 1.04)
            half_t = r_mid * step / 2.0 * jitter - gap / 2.0
            half_r = wall / 2.0 - gap / 2.0
            half_h = course_h / 2.0 - gap / 2.0
            p.box(stones[rng.randrange(len(stones))], (r_mid * cth, r_mid * sth, zc),
                  (cth, sth, 0.0), (-sth, cth, 0.0), (half_r, half_t, half_h))
    p.flush("fire_pit_wall")

    # Steel liner just inside the stone.
    p = _Parts(root, "fire_pit")
    p.tube(steel, r_in - 0.004, r_in - 0.010, 0.0, 0.34)
    p.flush("fire_pit_liner")

    # Lava rock bed, embers and split logs.
    p = _Parts(root, "fire_pit")
    for _ in range(150):
        rr = 0.36 * math.sqrt(rng.random())
        th = rng.uniform(0.0, TAU)
        s = rng.uniform(0.025, 0.05)
        p.blob(rock, (rr * math.cos(th), rr * math.sin(th), 0.02 + s * 0.5), s, rng)
    p.flush("fire_pit_rock", bevel=False)

    p = _Parts(root, "fire_pit")
    for _ in range(36):
        rr = 0.24 * math.sqrt(rng.random())
        th = rng.uniform(0.0, TAU)
        p.sphere(ember, (rr * math.cos(th), rr * math.sin(th), 0.125),
                 rng.uniform(0.014, 0.024), scale=(1.0, 1.0, 0.45), segs=8, rings=5)
    for ang, off in ((0.3, (0.02, 0.0)), (1.5, (-0.03, 0.02)),
                     (2.5, (0.0, -0.03)), (4.0, (0.04, 0.03))):
        cx, cy = off
        p.split_log(bark, (cx, cy, 0.135), (math.cos(ang), math.sin(ang), 0.0), 0.045, 0.42)
    p.flush("fire_pit_fuel", bevel=True)

    if lit:
        _light("fire_pit_glow", "POINT", root, (0.0, 0.0, 0.24), 350.0,
               (1.0, 0.42, 0.12), radius=0.12)
    return root


def make_adirondack_chair(color=(0.04, 0.05, 0.06)):
    """Classic slatted Adirondack, facing -Y, painted composite."""
    root = _root("adirondack_chair")
    paint = _paint(color)
    p = _Parts(root, "adirondack")
    w = 0.3375  # side frame centre x
    for sx in (-w, w):
        p.beam(paint, (sx, -0.40, 0.0), (sx, -0.25, 0.60), 0.04, 0.035)  # front leg to arm
        p.beam(paint, (sx, 0.40, 0.0), (sx, 0.20, 0.60), 0.04, 0.035)    # rear leg to arm
        p.beam(paint, (sx, 0.12, 0.40), (sx, 0.34, 0.93), 0.04, 0.035)   # back stile
        p.beam(paint, (sx, -0.27, 0.60), (sx, 0.22, 0.60), 0.075, 0.035)  # wide flat arm

    # Seat slats: five boards along the sloped seat line.
    s0 = Vector((0.0, -0.30, 0.35))
    s1 = Vector((0.0, 0.14, 0.40))
    ds = s1 - s0
    dsn = ds.normalized()
    for i in range(5):
        u = 0.035 + i * (ds.length - 0.07) / 4.0
        p.box(paint, s0 + dsn * u, (1, 0, 0), dsn, (0.32, 0.0325, 0.011))

    # Back slats fanning apart toward the top, tilted progressively.
    b0 = Vector((0.0, 0.12, 0.40))
    b1 = Vector((0.0, 0.34, 0.93))
    db = b1 - b0
    dbn = db.normalized()
    nrm = Vector((0.0, -dbn.z, dbn.y))  # points forward and up, away from the back
    for i, (s, tilt) in enumerate(zip((0.04, 0.12, 0.22, 0.33, 0.45), (-6, -3, 0, 3, 6))):
        a = math.radians(tilt)
        yd = Vector((0.0, dbn.y * math.cos(a) - dbn.z * math.sin(a),
                     dbn.y * math.sin(a) + dbn.z * math.cos(a)))
        yd.normalize()
        centre = b0 + dbn * s + nrm * 0.031
        p.box(paint, centre, (1, 0, 0), yd, (0.34, 0.035, 0.011))

    p.box(paint, (0.0, 0.0, 0.18), (1, 0, 0), (0, 1, 0), (w, 0.02, 0.02))  # low stretcher
    p.flush("adirondack")
    return root


def make_path_light(height=0.5, lit=True):
    """Bronze mushroom-hat path light with a frosted lens and a downward warm spot."""
    root = _root("path_light")
    bronze = _material("bronze_cast", (0.42, 0.30, 0.14), roughness=0.34, metallic=1.0)
    lens = _material("frosted_lens_lit" if lit else "frosted_lens_off", (0.85, 0.78, 0.62),
                     roughness=0.5, emission=(1.0, 0.78, 0.50),
                     emission_strength=4.0 if lit else 0.0)
    p = _Parts(root, "path_light")
    p.cyl(bronze, (0.0, 0.0, -0.05), (0, 0, 1), 0.009, 0.14, 12)  # stake, mostly buried
    p.cyl(bronze, (0.0, 0.0, height / 2), (0, 0, 1), 0.0125, height, 12)  # slim post
    p.dome(bronze, (0.0, 0.0, height), 0.075, 0.045)  # mushroom hat, 150 mm across
    p.cyl(lens, (0.0, 0.0, height - 0.0175), (0, 0, 1), 0.056, 0.025, 24)  # frosted lens
    p.flush("path_light")
    if lit:
        _light("path_light_spot", "SPOT", root, (0.0, 0.0, height - 0.045), 18.0,
               (1.0, 0.75, 0.45), radius=0.02, spot_deg=110.0, blend=0.5,
               rot=(0.0, 0.0, 0.0))
    return root


def make_uplight(lit=True, power=40, angle_deg=35):
    """Bronze bullet uplight on a stake, aimed straight up (+Z)."""
    root = _root("uplight")
    bronze = _material("bronze_cast", (0.42, 0.30, 0.14), roughness=0.34, metallic=1.0)
    lens = _material("uplight_lens_lit" if lit else "uplight_lens_off", (0.85, 0.78, 0.62),
                     roughness=0.5, emission=(1.0, 0.78, 0.50),
                     emission_strength=4.0 if lit else 0.0)
    p = _Parts(root, "uplight")
    p.cyl(bronze, (0.0, 0.0, 0.04), (0, 0, 1), 0.008, 0.28, 12)     # stake
    p.cyl(bronze, (0.0, 0.0, 0.215), (0, 0, 1), 0.030, 0.07, 20)    # bullet body
    p.cyl(lens, (0.0, 0.0, 0.252), (0, 0, 1), 0.026, 0.004, 20)     # lens cap
    p.flush("uplight")
    if lit:
        _light("uplight_spot", "SPOT", root, (0.0, 0.0, 0.258), power,
               (1.0, 0.78, 0.50), radius=0.02, spot_deg=angle_deg, blend=0.4,
               rot=(math.pi, 0.0, 0.0))  # spot looks down its -Z, so flip it to +Z
    return root


def make_bench(length=1.5):
    """Teak garden bench, six seat planks, slatted back, arms, facing -Y."""
    root = _root("bench")
    teak = _material("teak", (0.30, 0.17, 0.085), roughness=0.5,
                     tex=("wood", (0.16, 0.085, 0.04), 3.0), bump=0.25)
    hx = length / 2.0
    p = _Parts(root, "bench")
    for i in range(6):
        y = (i - 2.5) * 0.085
        p.box(teak, (0.0, y, 0.435), (1, 0, 0), (0, 1, 0), (hx, 0.0375, 0.015))
    for sy in (-0.20, 0.20):
        p.box(teak, (0.0, sy, 0.40), (1, 0, 0), (0, 1, 0), (hx - 0.06, 0.025, 0.025))
    for sx in (-(hx - 0.06), hx - 0.06):
        p.beam(teak, (sx, -0.22, 0.0), (sx, -0.22, 0.40), 0.05, 0.05)    # front leg
        p.beam(teak, (sx, 0.22, 0.0), (sx, 0.22, 0.40), 0.05, 0.05)      # rear leg
        p.beam(teak, (sx, 0.25, 0.45), (sx, 0.34, 0.86), 0.05, 0.04)     # back upright
        p.beam(teak, (sx, -0.22, 0.45), (sx, -0.25, 0.66), 0.05, 0.04)   # front arm post
        p.beam(teak, (sx, -0.25, 0.66), (sx, 0.30, 0.66), 0.06, 0.03)    # arm
    b0 = Vector((0.0, 0.25, 0.45))
    b1 = Vector((0.0, 0.34, 0.86))
    dbn = (b1 - b0).normalized()
    nrm = Vector((0.0, -dbn.z, dbn.y))
    for s in (0.06, 0.17, 0.28, 0.39):
        p.box(teak, b0 + dbn * s + nrm * 0.03, (1, 0, 0), dbn, (hx - 0.03, 0.04, 0.012))
    p.flush("bench")
    return root


def _safe_cosh(x):
    return math.cosh(min(x, 700.0))


def _catenary_a(length, sag):
    """Catenary parameter a with a * (cosh(L / 2a) - 1) = sag (bisection)."""
    lo, hi = max(length / 1000.0, 1e-4), 1e5
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        if mid * (_safe_cosh(length / (2 * mid)) - 1.0) > sag:
            lo = mid
        else:
            hi = mid
    return math.sqrt(lo * hi)


def _cable_samples(points, sag, per_span=80):
    out = [points[0]]
    for a_pt, b_pt in zip(points, points[1:]):
        horiz = math.hypot(b_pt.x - a_pt.x, b_pt.y - a_pt.y)
        a = _catenary_a(horiz, sag) if sag > 1e-4 and horiz > 1e-6 else None
        for k in range(1, per_span + 1):
            t = k / per_span
            dz = 0.0
            if a is not None:
                u = t * horiz
                dz = a * (_safe_cosh((u - horiz / 2) / a) - _safe_cosh(horiz / (2 * a)))
            out.append(a_pt.lerp(b_pt, t) + Vector((0.0, 0.0, dz)))
    return out


def _spaced_points(samples, spacing):
    """Points every `spacing` metres of arc length, starting half a spacing in."""
    out, target, acc = [], spacing / 2.0, 0.0
    for a_pt, b_pt in zip(samples, samples[1:]):
        seg = (b_pt - a_pt).length
        if seg <= 1e-9:
            continue
        while target <= acc + seg:
            out.append(a_pt.lerp(b_pt, (target - acc) / seg))
            target += spacing
        acc += seg
    return out


def make_string_lights(points, sag=0.25, spacing=0.6, lit=True):
    """Black cable catenary through `points` with warm Edison bulbs (emission only).

    Points are in the root's frame; the root sits at the origin, so they are world
    coordinates as well. `sag` is the drop of each span below its chord (m).
    """
    if len(points) < 2:
        raise ValueError("make_string_lights needs at least two points")
    root = _root("string_lights")
    pts = [Vector(q) for q in points]
    cable_mat = _material("cable_black", (0.03, 0.03, 0.032), roughness=0.5)
    samples = _cable_samples(pts, sag)

    curve = bpy.data.curves.new("string_cable", "CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth = 0.0025
    curve.bevel_resolution = 2
    curve.materials.append(cable_mat)
    spline = curve.splines.new("POLY")
    spline.points.add(len(samples) - 1)
    for pt, v in zip(spline.points, samples):
        pt.co = (v.x, v.y, v.z, 1.0)
    cable = _link(bpy.data.objects.new("string_cable", curve))
    cable.parent = root

    glass = _material("glass_clear", (0.90, 0.92, 0.94), roughness=0.03,
                      transmission=1.0, ior=1.45)
    filament = _material("filament_lit" if lit else "filament_unlit", (0.45, 0.28, 0.12),
                         roughness=0.6, emission=(1.0, 0.60, 0.25),
                         emission_strength=14.0 if lit else 0.0)
    socket = _material("socket_black", (0.035, 0.035, 0.035), roughness=0.45)

    p = _Parts(root, "string_lights")
    for k, c in enumerate(_spaced_points(samples, spacing)):
        if lit and k % 3 == 0:   # emission alone lights nothing nearby; one real lamp per three bulbs
            _light("string_bulb", "POINT", root, c + Vector((0.0, 0.0, -0.06)), 12.0, (1.0, 0.68, 0.38), radius=0.03)
        p.sphere(glass, c + Vector((0.0, 0.0, -0.05)), 0.026, scale=(1.0, 1.0, 1.35),
                 segs=16, rings=10)
        p.cyl(socket, c + Vector((0.0, 0.0, -0.012)), (0, 0, 1), 0.008, 0.02, 10)
        p.cyl(filament, c + Vector((0.0, 0.0, -0.05)), (0, 0, 1), 0.0015, 0.016, 6)
    p.flush("string_lights", bevel=False)
    return root


def make_catch_basin(size=0.3):
    """Square black plastic grate, flush with grade, with a dark sump underneath."""
    root = _root("catch_basin")
    plastic = _material("plastic_black", (0.035, 0.035, 0.037), roughness=0.42)
    p = _Parts(root, "catch_basin")
    hs = size / 2.0
    fw = 0.03
    top = 0.003
    th = 0.02
    zc = top - th / 2.0
    p.box(plastic, (0.0, hs - fw / 2, zc), (1, 0, 0), (0, 1, 0), (hs, fw / 2, th / 2))
    p.box(plastic, (0.0, -hs + fw / 2, zc), (1, 0, 0), (0, 1, 0), (hs, fw / 2, th / 2))
    p.box(plastic, (hs - fw / 2, 0.0, zc), (1, 0, 0), (0, 1, 0), (fw / 2, hs - fw, th / 2))
    p.box(plastic, (-hs + fw / 2, 0.0, zc), (1, 0, 0), (0, 1, 0), (fw / 2, hs - fw, th / 2))
    inner = hs - fw
    for i in range(6):
        y = -inner + (i + 0.5) * (2 * inner) / 6.0
        p.box(plastic, (0.0, y, zc), (1, 0, 0), (0, 1, 0), (inner, 0.006, th / 2))
    p.box(plastic, (0.0, 0.0, 0.0), (1, 0, 0), (0, 1, 0), (inner, inner, 0.001))  # dark sump
    p.flush("catch_basin")
    return root


def make_popup_emitter(diameter=0.1):
    """Green pop-up drainage emitter cap, flush with grade."""
    root = _root("popup_emitter")
    green = _material("popup_green", (0.07, 0.32, 0.11), roughness=0.36)
    vent = _material("popup_vent", (0.035, 0.035, 0.035), roughness=0.5)
    p = _Parts(root, "popup_emitter")
    p.cyl(green, (0.0, 0.0, -0.017), (0, 0, 1), diameter / 2, 0.046, 32)
    p.cyl(vent, (0.0, 0.0, 0.0065), (0, 0, 1), diameter * 0.2, 0.002, 16)
    p.flush("popup_emitter")
    return root


def _dining_chair(parent, alu, teak, loc, rz):
    g = _group("dining_chair", parent, loc, rz)
    p = _Parts(g, "dining_chair")
    for sx in (-0.24, 0.24):
        p.beam(alu, (sx, -0.23, 0.0), (sx, -0.23, 0.45), 0.03, 0.03)   # front leg
        p.beam(alu, (sx, 0.27, 0.0), (sx, 0.27, 0.88), 0.03, 0.03)     # back leg
        p.beam(alu, (sx, -0.23, 0.43), (sx, 0.27, 0.43), 0.03, 0.03)   # seat rail
    for i in range(5):
        p.box(teak, (0.0, -0.21 + i * 0.105, 0.44), (1, 0, 0), (0, 1, 0), (0.26, 0.045, 0.011))
    for z in (0.56, 0.64, 0.72, 0.80):
        p.box(teak, (0.0, 0.30, z), (1, 0, 0), (0, 1, 0), (0.26, 0.012, 0.035))
    p.flush("dining_chair")


def make_dining_set(seats=6):
    """Outdoor table, 1.9 x 0.95 x 0.74 m, with chairs down both long sides."""
    root = _root("dining_set")
    alu = _material("alu_dark_anodized", (0.07, 0.07, 0.075), roughness=0.35, metallic=1.0)
    teak = _material("teak", (0.30, 0.17, 0.085), roughness=0.5,
                     tex=("wood", (0.16, 0.085, 0.04), 3.0), bump=0.25)
    p = _Parts(root, "dining_table")
    for i in range(8):
        p.box(teak, (0.0, -0.475 + 0.055 + i * 0.12, 0.725), (1, 0, 0), (0, 1, 0),
              (0.95, 0.055, 0.015))
    for sx in (-0.85, 0.85):
        for sy in (-0.40, 0.40):
            p.box(alu, (sx, sy, 0.355), (1, 0, 0), (0, 1, 0), (0.025, 0.025, 0.355))
    for sy in (-0.40, 0.40):
        p.box(alu, (0.0, sy, 0.68), (1, 0, 0), (0, 1, 0), (0.85, 0.02, 0.03))
    for sx in (-0.85, 0.85):
        p.box(alu, (sx, 0.0, 0.68), (1, 0, 0), (0, 1, 0), (0.02, 0.40, 0.03))
    p.flush("dining_table")

    n_south = seats // 2
    n_north = seats - n_south
    spacing = min(0.62, 1.9 / max(n_north, n_south, 1))
    for n, y, rz in ((n_south, -0.825, math.pi), (n_north, 0.825, 0.0)):
        for i in range(n):
            x = (i - (n - 1) / 2.0) * spacing
            _dining_chair(root, alu, teak, (x, y, 0.0), rz)
    return root


# --------------------------------------------------------------------------- #
# Self-test
# --------------------------------------------------------------------------- #

def _ground():
    root = _root("test_ground")
    lawn = _material("ground_lawn", (0.05, 0.10, 0.03), roughness=0.9,
                     tex=("noise", (0.10, 0.17, 0.05), 3.0), bump=0.3)
    p = _Parts(root, "test_ground")
    p.box(lawn, (0.0, 0.0, -0.05), (1, 0, 0), (0, 1, 0), (60.0, 60.0, 0.05))
    p.flush("test_ground", bevel=False)


def _post(x, y, h):
    root = _root("test_post")
    wood = _material("teak", (0.30, 0.17, 0.085), roughness=0.5,
                     tex=("wood", (0.16, 0.085, 0.04), 3.0), bump=0.25)
    p = _Parts(root, "test_post")
    p.cyl(wood, (0.0, 0.0, h / 2), (0, 0, 1), 0.04, h, 12)
    p.flush("test_post")
    root.location = (x, y, 0.0)


def _setup_scene(scene, sun_strength, sun_elev_deg, sky_strength):
    with bpy.context.temp_override(scene=scene):
        _ground()
        make_fire_pit().location = (-4.6, 0.0, 0.0)
        make_adirondack_chair().location = (-2.4, 0.0, 0.0)
        make_path_light().location = (-1.2, -1.5, 0.0)
        make_path_light(height=0.6).location = (0.1, -1.5, 0.0)
        make_uplight().location = (-0.9, 1.4, 0.0)
        make_bench().location = (-4.6, 2.0, 0.0)
        for x, y, h in ((-6.5, 4.0, 2.6), (-1.5, 4.0, 2.6), (3.5, 4.0, 2.6)):
            _post(x, y, h)
        make_string_lights([(-6.5, 4.0, 2.6), (-1.5, 4.0, 2.6), (3.5, 4.0, 2.6)])
        make_catch_basin().location = (1.2, -2.4, 0.0)
        make_popup_emitter().location = (2.0, -2.4, 0.0)
        make_dining_set().location = (3.0, 0.0, 0.0)

        # Sun and physical sky (Blender 5 Sky texture, multiple scattering model).
        world = bpy.data.worlds.new("props_world")
        scene.world = world
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            world.use_nodes = True
        nt = world.node_tree
        bg = nt.nodes["Background"]
        sky = nt.nodes.new("ShaderNodeTexSky")
        sky.sky_type = "MULTIPLE_SCATTERING"
        sky.sun_elevation = math.radians(sun_elev_deg)
        sky.sun_rotation = math.radians(30.0)
        nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
        bg.inputs["Strength"].default_value = sky_strength

        sun = bpy.data.lights.new("props_sun", "SUN")
        sun.energy = sun_strength
        sun_ob = _link(bpy.data.objects.new("props_sun", sun))
        sun_ob.rotation_euler = (math.radians(90.0 - sun_elev_deg), 0.0, math.radians(30.0))

        cam_data = bpy.data.cameras.new("props_cam")
        cam_data.lens = 35.0
        cam = _link(bpy.data.objects.new("props_cam", cam_data))
        cam.location = (-0.8, -11.0, 3.4)
        direction = Vector((-0.8, 0.8, 0.6)) - cam.location
        cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        scene.camera = cam


def _render(scene, path):
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 64
    scene.cycles.use_denoising = True
    try:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    except TypeError:
        pass
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 4
    scene.render.resolution_x = 960
    scene.render.resolution_y = 540
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    try:
        scene.view_settings.view_transform = "AgX"
    except TypeError:
        scene.view_settings.view_transform = "Standard"
    scene.render.filepath = path
    with bpy.context.temp_override(scene=scene):
        bpy.ops.render.render(write_still=True)


def _selftest():
    """Render props_day.png (full sun) and props_dusk.png (very low sun) into previews/."""
    previews = os.path.join(HERE, "previews")
    os.makedirs(previews, exist_ok=True)
    # A fresh scene keeps the caller's data untouched.
    for label, sun, elev, sky in (("day", 1.6, 40.0, 0.25), ("dusk", 0.02, 4.0, 0.04)):
        scene = bpy.data.scenes.new(f"props_selftest_{label}")
        _setup_scene(scene, sun, elev, sky)
        _render(scene, os.path.join(previews, f"props_{label}.png"))


if __name__ == "__main__":
    _selftest()
