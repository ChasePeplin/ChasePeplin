"""Procedural photoreal plants for the backyard scene (Blender 5.x, Cycles).

Public API: make_tree, make_shrub, add_lawn, add_groundcover.
Trees/woody shrubs = branch mesh + Geometry Nodes instancing of leaf sprigs / flowers
(prototype collections are shared and live outside the scene).  Grasses/hosta/fern are
plain meshes.  Everything is procedural; no files are read.
"""
import math
import os
import random
import sys

import bpy
from mathutils import Matrix, Vector

# Seasonal switches a caller may flip before building.
OPTIONS = {"dogwood_bracts": False, "azalea_flowers": True, "hydrangea_flowers": True,
           "sweetspire_flowers": True, "liriope_spikes": True, "switchgrass_heads": True}

TAU = math.tau


# ----------------------------------------------------------------------------- helpers
def _col(r, g, b):
    return (r, g, b, 1.0)


def _smooth(a, b, x):
    t = min(max((x - a) / (b - a), 0.0), 1.0)
    return t * t * (3 - 2 * t)


def _en(node, name, idx=0):
    """idx-th *enabled* socket called `name` (nodes list sockets of all data types)."""
    s = [i for i in node.inputs if i.name == name and i.enabled]
    return s[idx]


def _eno(node, name="Value", idx=0):
    return [o for o in node.outputs if o.name == name and o.enabled][idx]


class MB:
    """Tiny mesh builder: verts, faces, per-loop UV, per-vertex 'lid' (random id), per-face material."""

    def __init__(self, xf=None):
        self.v, self.f, self.uv, self.lid, self.fm = [], [], [], [], []
        self.xf = xf  # optional 3x3 Matrix applied to appended vertices
        self.extra = {}

    def vert(self, p, lid=0.0):
        p = Vector(p)
        if self.xf is not None:
            p = self.xf @ p
        self.v.append((p.x, p.y, p.z))
        self.lid.append(lid)
        return len(self.v) - 1

    def face(self, idx, uvs, mat=0):
        self.f.append(tuple(idx))
        self.uv.extend(uvs)
        self.fm.append(mat)

    def build(self, name, mats):
        me = bpy.data.meshes.new(name)
        me.from_pydata(self.v, [], self.f)
        if self.f:
            uvl = me.uv_layers.new(name="UVMap")
            uvl.data.foreach_set("uv", [c for p in self.uv for c in p])
            me.polygons.foreach_set("use_smooth", [True] * len(self.f))
            me.polygons.foreach_set("material_index", self.fm)
        a = me.attributes.new("lid", "FLOAT", "POINT")
        a.data.foreach_set("value", self.lid)
        for k, (typ, vals) in self.extra.items():
            at = me.attributes.new(k, typ, "POINT")
            at.data.foreach_set("value" if typ != "FLOAT_VECTOR" else "vector",
                                vals if typ != "FLOAT_VECTOR" else [c for v in vals for c in v])
        for m in mats:
            me.materials.append(m)
        me.update()
        return me


def _frame(d, zref=Vector((0, 0, 1))):
    """3x3 with columns X,Y,Z; Y along d, Z = zref projected perpendicular to Y."""
    Y = Vector(d).normalized()
    X = Y.cross(zref)
    if X.length < 1e-3:
        X = Y.cross(Vector((1, 0, 0)))
        if X.length < 1e-3:
            X = Y.cross(Vector((0, 1, 0)))
    X.normalize()
    Z = X.cross(Y)
    return Matrix((X, Y, Z)).transposed()


# ----------------------------------------------------------------------------- leaf geometry
def add_leaf(mb, o, M, L, W, prof, lid, cols=3, rows=8, cup=0.0, fold=0.0, arch=0.0, ripple=0.0, rng=None):
    """Leaf blade grid along local +Y, width along X, normal +Z.  prof(t)->0..1 half width profile."""
    base = len(mb.v)
    for i in range(rows + 1):
        t = i / rows
        w = max(prof(t), 0.004) * W / 2
        for j in range(cols):
            s = -1 + 2 * j / (cols - 1)
            z = fold * w * abs(s) + cup * w * s * s - arch * L * t * t
            if ripple:
                z += ripple * W * math.sin(t * 17 + s * 3.0 + lid * 40) * abs(s)
            mb.vert(o + M @ Vector((s * w, t * L, z)), lid)
    for i in range(rows):
        for j in range(cols - 1):
            a = base + i * cols + j
            b, c, d = a + 1, a + cols + 1, a + cols
            mb.face((a, b, c, d), [(j / (cols - 1), i / rows), ((j + 1) / (cols - 1), i / rows),
                                   ((j + 1) / (cols - 1), (i + 1) / rows), (j / (cols - 1), (i + 1) / rows)])


def add_strip(mb, pts, widths, lid, nrm=Vector((0, 0, 1))):
    """Thin strip along a polyline (stems, petioles, blades)."""
    base = len(mb.v)
    n = len(pts)
    for i, p in enumerate(pts):
        t = (pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)])
        side = t.cross(nrm)
        if side.length < 1e-6:
            side = Vector((1, 0, 0))
        side.normalize()
        w = widths[i] / 2
        mb.vert(p - side * w, lid)
        mb.vert(p + side * w, lid)
    for i in range(n - 1):
        a = base + 2 * i
        mb.face((a, a + 1, a + 3, a + 2), [(0, i / (n - 1)), (1, i / (n - 1)), (1, (i + 1) / (n - 1)), (0, (i + 1) / (n - 1))])


def P_ovate(p=0.8, q=0.9):
    return lambda t: math.sin(math.pi * max(t, 0) ** p) ** q


def P_lobed(lobes, depth, base=None, phase=0.3):
    base = base or P_ovate(0.75, 0.8)

    def f(t):
        lb = 0.5 + 0.5 * math.cos(TAU * lobes * t + phase)
        return base(t) * ((1 - depth) + depth * lb ** 0.8)
    return f


def P_serrate(base, teeth, amp):
    return lambda t: base(t) * (1 + amp * (((t * teeth) % 1.0) - 0.5))


def add_palmate(mb, o, M, R, lobes, spread, sigma, floor, lid, cup=0.12, serr=0.04, teeth=36, petiole=0.8, N=44):
    """Maple-type leaf: centre + radial outline with `lobes` lobes (angles in degrees), plus petiole."""
    c = o + M @ Vector((0, R * 0.32 + R * petiole, 0))
    ang0 = 90.0
    la = [ang0 + spread * (k - (lobes - 1) / 2) for k in range(lobes)]
    ci = mb.vert(c, lid)
    ring = []
    for i in range(N):
        th = TAU * i / N
        deg = math.degrees(th)
        m = 0.0
        for a in la:
            dl = abs((deg - a + 180) % 360 - 180)
            m = max(m, math.exp(-(dl / sigma) ** 2))
        r = R * (floor + (1 - floor) * m)
        dn = abs((deg - 270 + 180) % 360 - 180)
        r *= 0.25 + 0.75 * _smooth(0, 40, dn)
        r *= 1 + serr * math.sin(th * teeth + lid * 9)
        x, y = r * math.cos(th), r * math.sin(th)
        z = -cup * r * r / R + 0.04 * R * math.sin(th * lobes)
        ring.append(mb.vert(c + M @ Vector((x, y, z)), lid))
    for i in range(N):
        a, b = ring[i], ring[(i + 1) % N]
        pa, pb = Vector(mb.v[a]), Vector(mb.v[b])
        mb.face((ci, a, b), [(0.5, 0.5), (0.5 + 0.5 * math.cos(TAU * i / N), 0.5 + 0.5 * math.sin(TAU * i / N)),
                             (0.5 + 0.5 * math.cos(TAU * (i + 1) / N), 0.5 + 0.5 * math.sin(TAU * (i + 1) / N))])
    # petiole
    pts = [o + M @ Vector((0, R * petiole * k / 3 + 0.0, 0.0 - 0.01 * R * k)) for k in range(4)]
    pts[-1] = c + M @ Vector((0, -R * 0.1, 0))
    add_strip(mb, pts, [R * 0.07, R * 0.06, R * 0.05, R * 0.04], lid)


def add_blade(mb, base, az, tilt0, bend, L, W, lid, segs=4, twist=0.0, mat=0):
    """Grass blade (Z-up): starts at tilt0 rad from vertical, curls by `bend` rad over its length."""
    pos = Vector(base)
    rows = []
    for i in range(segs + 1):
        t = i / segs
        tl = tilt0 + bend * t * t
        d = Vector((math.sin(tl) * math.cos(az), math.sin(tl) * math.sin(az), math.cos(tl)))
        side = Vector((-math.sin(az), math.cos(az), 0))
        nrm = d.cross(side)
        tw = twist * t
        side = side * math.cos(tw) + nrm * math.sin(tw)
        w = W * (1 - t ** 2.2) * 0.5 + 0.0002
        rows.append((pos.copy(), side, w))
        pos = pos + d * (L / segs)
    i0 = len(mb.v)
    for p, s, w in rows:
        mb.vert(p - s * w, lid)
        mb.vert(p + s * w, lid)
    for i in range(segs):
        a = i0 + 2 * i
        v0, v1 = i / segs, (i + 1) / segs
        mb.face((a, a + 1, a + 3, a + 2), [(0, v0), (1, v0), (1, v1), (0, v1)], mat)


def add_needle(mb, o, d, L, W, lid, bend=0.15):
    d = Vector(d).normalized()
    side = d.cross(Vector((0, 0, 1)))
    if side.length < 1e-3:
        side = Vector((1, 0, 0))
    side.normalize()
    sag = Vector((0, 0, -1)) * bend * L
    pts = [o, o + d * L * 0.5 + sag * 0.5, o + d * L + sag]
    i0 = len(mb.v)
    for k, p in enumerate(pts):
        w = W * (1.0 if k < 2 else 0.2) / 2
        mb.vert(p - side * w, lid)
        mb.vert(p + side * w, lid)
    for i in range(2):
        a = i0 + 2 * i
        mb.face((a, a + 1, a + 3, a + 2), [(0, i / 2), (1, i / 2), (1, (i + 1) / 2), (0, (i + 1) / 2)])


# ----------------------------------------------------------------------------- materials
def _new_mat(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    m.node_tree.nodes.clear()
    return m


def _leaf_mat(name, stops, rough=0.45, trans=0.3, vein=0.0, vscale=7.0, bump=0.15, margin=None,
              grad=0.0, spec=0.45, vein_col=(1.5, 1.45, 1.0), tint_spread=0.35, back=None):
    """Leaf/petal/blade material.  stops=[(pos,rgb)] ramped by per-leaf random 'lid' + per-instance random."""
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = _new_mat(name)
    nt = m.node_tree
    N, L = nt.nodes, nt.links
    out = N.new("ShaderNodeOutputMaterial")
    attr = N.new("ShaderNodeAttribute")
    attr.attribute_name = "lid"
    oi = N.new("ShaderNodeObjectInfo")
    m1 = N.new("ShaderNodeMath")
    m1.operation = "MULTIPLY"
    m1.inputs[1].default_value = tint_spread
    L.new(oi.outputs["Random"], m1.inputs[0])
    m2 = N.new("ShaderNodeMath")
    m2.operation = "MULTIPLY_ADD"
    m2.inputs[1].default_value = 1.0 - tint_spread
    L.new(attr.outputs["Fac"], m2.inputs[0])
    L.new(m1.outputs[0], m2.inputs[2])
    ramp = N.new("ShaderNodeValToRGB")
    cr = ramp.color_ramp
    cr.elements[0].position = stops[0][0]
    cr.elements[0].color = _col(*stops[0][1])
    cr.elements[1].position = stops[-1][0]
    cr.elements[1].color = _col(*stops[-1][1])
    for pos, c in stops[1:-1]:
        e = cr.elements.new(pos)
        e.color = _col(*c)
    L.new(m2.outputs[0], ramp.inputs[0])
    color = ramp.outputs[0]
    tc = N.new("ShaderNodeTexCoord")
    sep = N.new("ShaderNodeSeparateXYZ")
    L.new(tc.outputs["UV"], sep.inputs[0])
    height = None
    if vein > 0:
        ab = N.new("ShaderNodeMath")
        ab.operation = "SUBTRACT"
        ab.inputs[1].default_value = 0.5
        L.new(sep.outputs[0], ab.inputs[0])
        ab2 = N.new("ShaderNodeMath")
        ab2.operation = "ABSOLUTE"
        L.new(ab.outputs[0], ab2.inputs[0])
        cx = N.new("ShaderNodeMath")
        cx.operation = "MULTIPLY_ADD"
        cx.inputs[1].default_value = 1.3
        L.new(ab2.outputs[0], cx.inputs[0])
        L.new(sep.outputs[1], cx.inputs[2])
        cb = N.new("ShaderNodeCombineXYZ")
        L.new(cx.outputs[0], cb.inputs[0])
        wv = N.new("ShaderNodeTexWave")
        wv.wave_type = "BANDS"
        wv.bands_direction = "X"
        wv.wave_profile = "SAW"
        wv.inputs["Scale"].default_value = vscale
        wv.inputs["Distortion"].default_value = 0.5
        wv.inputs["Detail"].default_value = 1.0
        L.new(cb.outputs[0], wv.inputs["Vector"])
        pw = N.new("ShaderNodeMath")
        pw.operation = "POWER"
        pw.inputs[1].default_value = 5.0
        L.new(wv.outputs["Factor"], pw.inputs[0])
        rib = N.new("ShaderNodeMath")
        rib.operation = "LESS_THAN"
        rib.inputs[1].default_value = 0.025
        L.new(ab2.outputs[0], rib.inputs[0])
        vm = N.new("ShaderNodeMath")
        vm.operation = "MAXIMUM"
        L.new(pw.outputs[0], vm.inputs[0])
        L.new(rib.outputs[0], vm.inputs[1])
        height = vm.outputs[0]
        lt = N.new("ShaderNodeMix")
        lt.data_type = "RGBA"
        lt.blend_type = "MULTIPLY"
        _en(lt, "Factor").default_value = 1.0
        L.new(color, _en(lt, "A"))
        _en(lt, "B").default_value = _col(*vein_col)
        mx = N.new("ShaderNodeMix")
        mx.data_type = "RGBA"
        L.new(vm.outputs[0], _en(mx, "Factor"))
        # fade by `vein`
        fm = N.new("ShaderNodeMath")
        fm.operation = "MULTIPLY"
        fm.inputs[1].default_value = vein
        L.new(vm.outputs[0], fm.inputs[0])
        L.new(fm.outputs[0], _en(mx, "Factor"))
        L.new(color, _en(mx, "A"))
        L.new(lt.outputs["Result"], _en(mx, "B"))
        color = mx.outputs["Result"]
    if margin:
        mcol, mw = margin
        ab = N.new("ShaderNodeMath")
        ab.operation = "SUBTRACT"
        ab.inputs[1].default_value = 0.5
        L.new(sep.outputs[0], ab.inputs[0])
        a2 = N.new("ShaderNodeMath")
        a2.operation = "ABSOLUTE"
        L.new(ab.outputs[0], a2.inputs[0])
        nz = N.new("ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = 9.0
        nzm = N.new("ShaderNodeMath")
        nzm.operation = "MULTIPLY_ADD"
        nzm.inputs[1].default_value = 0.08
        L.new(nz.outputs["Factor"], nzm.inputs[0])
        L.new(a2.outputs[0], nzm.inputs[2])
        mr = N.new("ShaderNodeMapRange")
        mr.inputs["From Min"].default_value = 0.5 - mw
        mr.inputs["From Max"].default_value = 0.5 - mw + 0.05
        L.new(nzm.outputs[0], mr.inputs["Value"])
        # a2 range 0..0.5; offset by noise (0..0.25)
        mm = N.new("ShaderNodeMix")
        mm.data_type = "RGBA"
        L.new(mr.outputs["Result"], _en(mm, "Factor"))
        L.new(color, _en(mm, "A"))
        _en(mm, "B").default_value = _col(*mcol)
        color = mm.outputs["Result"]
    if grad:
        gr = N.new("ShaderNodeMapRange")
        gr.inputs["To Min"].default_value = grad
        gr.inputs["To Max"].default_value = 1.0
        gr.inputs["From Max"].default_value = 0.5
        L.new(sep.outputs[1], gr.inputs["Value"])
        gm = N.new("ShaderNodeMix")
        gm.data_type = "RGBA"
        gm.blend_type = "MULTIPLY"
        _en(gm, "Factor").default_value = 1.0
        L.new(color, _en(gm, "A"))
        L.new(gr.outputs["Result"], _en(gm, "B"))
        color = gm.outputs["Result"]
    if back:
        ngm = N.new("ShaderNodeNewGeometry")
        bm = N.new("ShaderNodeMix")
        bm.data_type = "RGBA"
        L.new(ngm.outputs["Backfacing"], _en(bm, "Factor"))
        L.new(color, _en(bm, "A"))
        _en(bm, "B").default_value = _col(*back)
        color = bm.outputs["Result"]
    pr = N.new("ShaderNodeBsdfPrincipled")
    pr.inputs["Roughness"].default_value = rough
    pr.inputs["Specular IOR Level"].default_value = spec
    L.new(color, pr.inputs["Base Color"])
    nzb = N.new("ShaderNodeTexNoise")
    nzb.inputs["Scale"].default_value = 60.0
    nzb.inputs["Detail"].default_value = 3.0
    hv = nzb.outputs["Factor"]
    if height is not None:
        hm = N.new("ShaderNodeMath")
        hm.operation = "MULTIPLY_ADD"
        hm.inputs[1].default_value = 0.35
        L.new(height, hm.inputs[0])
        L.new(hv, hm.inputs[2])
        hv = hm.outputs[0]
    bp = N.new("ShaderNodeBump")
    bp.inputs["Strength"].default_value = bump
    bp.inputs["Distance"].default_value = 0.005
    L.new(hv, bp.inputs["Height"])
    L.new(bp.outputs["Normal"], pr.inputs["Normal"])
    shader = pr.outputs["BSDF"]
    if trans > 0:
        tr = N.new("ShaderNodeBsdfTranslucent")
        tcm = N.new("ShaderNodeMix")
        tcm.data_type = "RGBA"
        tcm.blend_type = "MULTIPLY"
        _en(tcm, "Factor").default_value = 1.0
        L.new(color, _en(tcm, "A"))
        _en(tcm, "B").default_value = _col(1.25, 1.2, 0.55)
        L.new(tcm.outputs["Result"], tr.inputs["Color"])
        ms = N.new("ShaderNodeMixShader")
        ms.inputs[0].default_value = trans
        L.new(shader, ms.inputs[1])
        L.new(tr.outputs[0], ms.inputs[2])
        shader = ms.outputs[0]
    L.new(shader, out.inputs["Surface"])
    return m


def _bark_mat(name, ca, cb, scale=(5, 1.5), crack=0.7, bump=0.5, kind="furrow", dark=(0.02, 0.015, 0.012)):
    """Bark: UV in metres (u around trunk, v along).  kind: furrow | plate | smooth | birch | block."""
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = _new_mat(name)
    nt = m.node_tree
    N, L = nt.nodes, nt.links
    out = N.new("ShaderNodeOutputMaterial")
    tc = N.new("ShaderNodeTexCoord")
    mp = N.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (scale[0], scale[1], 1.0)
    L.new(tc.outputs["UV"], mp.inputs["Vector"])
    vo = N.new("ShaderNodeTexVoronoi")
    vo.feature = "DISTANCE_TO_EDGE"
    vo.inputs["Scale"].default_value = 1.0
    vo.inputs["Randomness"].default_value = 1.0
    L.new(mp.outputs[0], vo.inputs["Vector"])
    nz = N.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 3.0 if kind != "birch" else 2.5
    nz.inputs["Detail"].default_value = 8.0
    nz.inputs["Roughness"].default_value = 0.65
    L.new(mp.outputs[0], nz.inputs["Vector"])
    nz2 = N.new("ShaderNodeTexNoise")  # fine grain, isotropic in uv
    nz2.inputs["Scale"].default_value = 40.0
    nz2.inputs["Detail"].default_value = 6.0
    L.new(tc.outputs["UV"], nz2.inputs["Vector"])
    # crack mask: 0 in crack, 1 on ridge
    cm = N.new("ShaderNodeMapRange")
    cm.inputs["From Min"].default_value = 0.0
    cm.inputs["From Max"].default_value = 0.16 if kind in ("furrow", "plate", "block") else 0.05
    L.new(vo.outputs["Distance"], cm.inputs["Value"])
    if kind == "smooth":
        cm.inputs["To Min"].default_value = 0.85
    rc = N.new("ShaderNodeValToRGB")
    rc.color_ramp.elements[0].color = _col(*ca)
    rc.color_ramp.elements[1].color = _col(*cb)
    L.new(nz.outputs["Factor"], rc.inputs[0])
    color = rc.outputs[0]
    if kind in ("furrow", "plate", "block"):
        dm = N.new("ShaderNodeMix")
        dm.data_type = "RGBA"
        dm.blend_type = "MIX"
        mcr = N.new("ShaderNodeMath")
        mcr.operation = "MULTIPLY"
        mcr.inputs[1].default_value = crack
        inv = N.new("ShaderNodeMath")
        inv.operation = "SUBTRACT"
        inv.inputs[0].default_value = 1.0
        L.new(cm.outputs["Result"], inv.inputs[1])
        L.new(inv.outputs[0], mcr.inputs[0])
        L.new(mcr.outputs[0], _en(dm, "Factor"))
        L.new(color, _en(dm, "A"))
        _en(dm, "B").default_value = _col(*dark)
        color = dm.outputs["Result"]
    if kind == "birch":
        # horizontal lenticels + dark peeling patches
        mp2 = N.new("ShaderNodeMapping")
        mp2.inputs["Scale"].default_value = (2.0, 55.0, 1.0)
        L.new(tc.outputs["UV"], mp2.inputs["Vector"])
        ln = N.new("ShaderNodeTexNoise")
        ln.inputs["Scale"].default_value = 1.2
        ln.inputs["Detail"].default_value = 2.0
        L.new(mp2.outputs[0], ln.inputs["Vector"])
        lm = N.new("ShaderNodeMapRange")
        lm.inputs["From Min"].default_value = 0.6
        lm.inputs["From Max"].default_value = 0.68
        L.new(ln.outputs["Factor"], lm.inputs["Value"])
        pm = N.new("ShaderNodeMapRange")
        pm.inputs["From Min"].default_value = 0.52
        pm.inputs["From Max"].default_value = 0.6
        L.new(nz.outputs["Factor"], pm.inputs["Value"])
        c1 = N.new("ShaderNodeMix")
        c1.data_type = "RGBA"
        L.new(pm.outputs["Result"], _en(c1, "Factor"))
        L.new(color, _en(c1, "A"))
        _en(c1, "B").default_value = _col(*cb)
        c2 = N.new("ShaderNodeMix")
        c2.data_type = "RGBA"
        L.new(lm.outputs["Result"], _en(c2, "Factor"))
        L.new(c1.outputs["Result"], _en(c2, "A"))
        _en(c2, "B").default_value = _col(*dark)
        color = c2.outputs["Result"]
        hsrc = pm.outputs["Result"]
    else:
        hsrc = cm.outputs["Result"]
    g = N.new("ShaderNodeMix")
    g.data_type = "RGBA"
    g.blend_type = "MULTIPLY"
    _en(g, "Factor").default_value = 0.5
    L.new(color, _en(g, "A"))
    gr = N.new("ShaderNodeValToRGB")
    gr.color_ramp.elements[0].color = _col(0.55, 0.55, 0.55)
    gr.color_ramp.elements[1].color = _col(1.0, 1.0, 1.0)
    L.new(nz2.outputs["Factor"], gr.inputs[0])
    L.new(gr.outputs[0], _en(g, "B"))
    color = g.outputs["Result"]
    hm = N.new("ShaderNodeMath")
    hm.operation = "MULTIPLY_ADD"
    hm.inputs[1].default_value = 0.35
    L.new(nz2.outputs["Factor"], hm.inputs[0])
    L.new(hsrc, hm.inputs[2])
    bp = N.new("ShaderNodeBump")
    bp.inputs["Strength"].default_value = bump
    bp.inputs["Distance"].default_value = 0.03
    L.new(hm.outputs[0], bp.inputs["Height"])
    pr = N.new("ShaderNodeBsdfPrincipled")
    pr.inputs["Roughness"].default_value = 0.85 if kind != "birch" else 0.55
    pr.inputs["Specular IOR Level"].default_value = 0.3
    L.new(color, pr.inputs["Base Color"])
    L.new(bp.outputs["Normal"], pr.inputs["Normal"])
    L.new(pr.outputs["BSDF"], out.inputs["Surface"])
    return m


# ----- named material factories (all prefixed plant_)
def M_(key):
    f = _MATS[key]
    return f()


_MATS = {
    "oak_leaf": lambda: _leaf_mat("plant_oak_leaf", [(0, (0.035, 0.085, 0.02)), (0.5, (0.07, 0.15, 0.035)), (1, (0.13, 0.21, 0.04))], vein=0.5, vscale=6, trans=0.35),
    "pine_needle": lambda: _leaf_mat("plant_pine_needle", [(0, (0.03, 0.065, 0.025)), (1, (0.075, 0.12, 0.04))], rough=0.5, trans=0.25, grad=0.55),
    "maple_leaf": lambda: _leaf_mat("plant_maple_leaf", [(0, (0.04, 0.1, 0.025)), (0.7, (0.1, 0.17, 0.04)), (1, (0.16, 0.18, 0.04))], vein=0.45, vscale=5, trans=0.38),
    "birch_leaf": lambda: _leaf_mat("plant_birch_leaf", [(0, (0.06, 0.14, 0.03)), (1, (0.16, 0.26, 0.05))], vein=0.4, vscale=8, trans=0.4),
    "jmaple_leaf": lambda: _leaf_mat("plant_jmaple_leaf", [(0, (0.12, 0.012, 0.02)), (0.6, (0.2, 0.025, 0.03)), (1, (0.3, 0.06, 0.035))], vein=0.25, vscale=5, trans=0.5, rough=0.4),
    "dogwood_leaf": lambda: _leaf_mat("plant_dogwood_leaf", [(0, (0.045, 0.11, 0.03)), (1, (0.11, 0.2, 0.05))], vein=0.55, vscale=9, trans=0.35),
    "hydrangea_leaf": lambda: _leaf_mat("plant_hydrangea_leaf", [(0, (0.04, 0.11, 0.03)), (1, (0.1, 0.2, 0.05))], vein=0.5, vscale=9, trans=0.3, bump=0.3),
    "oakleaf_hyd_leaf": lambda: _leaf_mat("plant_oakleaf_hyd_leaf", [(0, (0.04, 0.1, 0.025)), (1, (0.1, 0.18, 0.04))], vein=0.5, vscale=7, trans=0.3, bump=0.3),
    "boxwood_leaf": lambda: _leaf_mat("plant_boxwood_leaf", [(0, (0.03, 0.085, 0.03)), (1, (0.08, 0.17, 0.05))], vein=0.15, rough=0.3, trans=0.15, spec=0.6),
    "inkberry_leaf": lambda: _leaf_mat("plant_inkberry_leaf", [(0, (0.02, 0.06, 0.025)), (1, (0.055, 0.12, 0.04))], rough=0.3, trans=0.15, spec=0.6),
    "azalea_leaf": lambda: _leaf_mat("plant_azalea_leaf", [(0, (0.03, 0.08, 0.025)), (1, (0.075, 0.15, 0.04))], vein=0.2, rough=0.4, trans=0.25),
    "sweetspire_leaf": lambda: _leaf_mat("plant_sweetspire_leaf", [(0, (0.05, 0.12, 0.03)), (1, (0.12, 0.2, 0.05))], vein=0.4, vscale=8, trans=0.35),
    "hosta_blue": lambda: _leaf_mat("plant_hosta_blue", [(0, (0.035, 0.09, 0.07)), (1, (0.07, 0.15, 0.1))], vein=0.45, vscale=13, rough=0.35, trans=0.3, bump=0.5),
    "hosta_var": lambda: _leaf_mat("plant_hosta_var", [(0, (0.05, 0.12, 0.05)), (1, (0.1, 0.18, 0.07))], vein=0.45, vscale=13, rough=0.35, trans=0.3, bump=0.5, margin=((0.55, 0.5, 0.25), 0.1)),
    "fern": lambda: _leaf_mat("plant_fern", [(0, (0.025, 0.07, 0.025)), (1, (0.06, 0.13, 0.04))], rough=0.5, trans=0.3, grad=0.6),
    "forest_grass": lambda: _leaf_mat("plant_forest_grass", [(0, (0.12, 0.17, 0.03)), (1, (0.27, 0.27, 0.05))], rough=0.5, trans=0.4, grad=0.5),
    "switchgrass": lambda: _leaf_mat("plant_switchgrass", [(0, (0.08, 0.14, 0.05)), (1, (0.2, 0.22, 0.07))], rough=0.5, trans=0.35, grad=0.6),
    "liriope": lambda: _leaf_mat("plant_liriope", [(0, (0.018, 0.05, 0.02)), (1, (0.045, 0.1, 0.035))], rough=0.35, trans=0.2, grad=0.55, spec=0.6),
    "lawn": lambda: _leaf_mat("plant_lawn_blade", [(0, (0.06, 0.12, 0.02)), (0.45, (0.035, 0.085, 0.018)), (0.82, (0.018, 0.05, 0.014)), (0.91, (0.02, 0.055, 0.015)), (0.915, (0.17, 0.12, 0.05)), (1, (0.2, 0.14, 0.06))], rough=0.55, trans=0.15, grad=0.35, tint_spread=0.25),
    "lawn_zoysia": lambda: _leaf_mat("plant_lawn_zoysia", [(0, (0.10, 0.20, 0.028)), (0.5, (0.06, 0.14, 0.024)), (0.9, (0.04, 0.105, 0.02)), (0.97, (0.045, 0.11, 0.022)), (1, (0.14, 0.13, 0.05))], rough=0.6, trans=0.12, grad=0.3, tint_spread=0.3),
    "magnolia_leaf": lambda: _leaf_mat("plant_magnolia_leaf", [(0, (0.015, 0.045, 0.02)), (1, (0.04, 0.085, 0.03))], vein=0.2, vscale=10, rough=0.25, trans=0.1, spec=0.7, back=(0.1, 0.06, 0.03)),
    "holly_leaf": lambda: _leaf_mat("plant_holly_leaf", [(0, (0.012, 0.04, 0.018)), (1, (0.035, 0.08, 0.03))], vein=0.15, rough=0.22, trans=0.08, spec=0.8),
    "holly_berry": lambda: _leaf_mat("plant_holly_berry", [(0, (0.35, 0.015, 0.012)), (1, (0.55, 0.035, 0.02))], rough=0.25, trans=0.0, spec=0.7),
    "redbud_leaf": lambda: _leaf_mat("plant_redbud_leaf", [(0, (0.04, 0.1, 0.03)), (1, (0.1, 0.17, 0.045))], vein=0.5, vscale=6, trans=0.4),
    "crypto_needle": lambda: _leaf_mat("plant_crypto_needle", [(0, (0.03, 0.08, 0.045)), (1, (0.07, 0.14, 0.09))], rough=0.55, trans=0.2, grad=0.5),
    "magnolia_flower": lambda: _leaf_mat("plant_flower_magnolia", [(0, (0.7, 0.68, 0.6)), (1, (0.82, 0.8, 0.72))], rough=0.4, trans=0.4, spec=0.4),
    "pine_straw": lambda: _leaf_mat("plant_pine_straw", [(0, (0.2, 0.09, 0.04)), (0.5, (0.33, 0.17, 0.07)), (1, (0.4, 0.26, 0.12))], rough=0.7, trans=0.0, spec=0.2),
    "leaf_litter": lambda: _leaf_mat("plant_leaf_litter", [(0, (0.08, 0.04, 0.02)), (0.5, (0.18, 0.09, 0.035)), (1, (0.3, 0.17, 0.07))], rough=0.65, trans=0.15, vein=0.3, vscale=6, spec=0.25),
    "hydrangea_panicle": lambda: _leaf_mat("plant_flower_white_cream", [(0, (0.6, 0.6, 0.5)), (1, (0.78, 0.76, 0.68))], rough=0.5, trans=0.5, spec=0.3),
    "hydrangea_mop": lambda: _leaf_mat("plant_flower_mophead", [(0, (0.62, 0.65, 0.55)), (0.5, (0.75, 0.75, 0.68)), (1, (0.8, 0.8, 0.75))], rough=0.5, trans=0.5, spec=0.3),
    "azalea_a": lambda: _leaf_mat("plant_flower_azalea", [(0, (0.55, 0.04, 0.2)), (1, (0.75, 0.12, 0.38))], rough=0.45, trans=0.45, spec=0.3),
    "dogwood_bract": lambda: _leaf_mat("plant_flower_dogwood", [(0, (0.68, 0.66, 0.62)), (1, (0.8, 0.78, 0.74))], rough=0.5, trans=0.45, spec=0.3),
    "sweetspire_flower": lambda: _leaf_mat("plant_flower_sweetspire", [(0, (0.66, 0.68, 0.58)), (1, (0.78, 0.78, 0.7))], rough=0.5, trans=0.4),
    "liriope_flower": lambda: _leaf_mat("plant_flower_liriope", [(0, (0.14, 0.04, 0.3)), (1, (0.3, 0.1, 0.5))], rough=0.5, trans=0.3),
    "switch_head": lambda: _leaf_mat("plant_switchgrass_head", [(0, (0.28, 0.2, 0.2)), (1, (0.45, 0.35, 0.3))], rough=0.6, trans=0.4),
    "stem_green": lambda: _leaf_mat("plant_stem_green", [(0, (0.1, 0.16, 0.05)), (1, (0.2, 0.22, 0.08))], rough=0.5, trans=0.0),
    "bark_oak": lambda: _bark_mat("plant_bark_oak", (0.06, 0.05, 0.04), (0.16, 0.135, 0.11), (4, 1.4), 0.8, 0.9, "furrow"),
    "bark_pine": lambda: _bark_mat("plant_bark_pine", (0.12, 0.06, 0.04), (0.22, 0.11, 0.07), (6, 2.2), 0.7, 0.9, "plate", dark=(0.025, 0.015, 0.012)),
    "bark_maple": lambda: _bark_mat("plant_bark_maple", (0.14, 0.12, 0.1), (0.25, 0.22, 0.19), (14, 2.5), 0.25, 0.35, "furrow"),
    "bark_birch": lambda: _bark_mat("plant_bark_birch", (0.5, 0.36, 0.27), (0.6, 0.5, 0.4), (3, 1.0), 0.0, 0.5, "birch"),
    "bark_jmaple": lambda: _bark_mat("plant_bark_jmaple", (0.08, 0.06, 0.05), (0.15, 0.11, 0.09), (14, 3), 0.2, 0.3, "smooth"),
    "bark_dogwood": lambda: _bark_mat("plant_bark_dogwood", (0.1, 0.085, 0.075), (0.19, 0.17, 0.15), (12, 12), 0.7, 0.7, "block"),
    "bark_shrub": lambda: _bark_mat("plant_bark_shrub", (0.12, 0.08, 0.06), (0.22, 0.16, 0.11), (20, 5), 0.2, 0.25, "smooth"),
}


# ----------------------------------------------------------------------------- tubes & skeleton
def add_tube(mb, pts, rad, sides, uvu=1.0):
    n = len(pts)
    tans = []
    for i in range(n):
        t = pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)]
        tans.append(t.normalized() if t.length > 1e-9 else Vector((0, 0, 1)))
    nrm = tans[0].cross(Vector((0, 0, 1)))
    if nrm.length < 1e-3:
        nrm = tans[0].cross(Vector((1, 0, 0)))
    nrm.normalize()
    circ = TAU * rad[0] * uvu
    rings = []
    vlen = 0.0
    for i in range(n):
        t = tans[i]
        nrm = (nrm - t * nrm.dot(t)).normalized()
        b = t.cross(nrm)
        if i:
            vlen += (pts[i] - pts[i - 1]).length
        r = rad[i]
        ring = [mb.vert(pts[i] + (nrm * math.cos(TAU * k / sides) + b * math.sin(TAU * k / sides)) * r, 0.0) for k in range(sides)]
        rings.append((ring, vlen))
    for i in range(n - 1):
        (ra, va), (rb, vb) = rings[i], rings[i + 1]
        for k in range(sides):
            k2 = (k + 1) % sides
            u0, u1 = circ * k / sides, circ * (k + 1) / sides
            mb.face((ra[k], ra[k2], rb[k2], rb[k]), [(u0, va), (u1, va), (u1, vb), (u0, vb)])


class Plant:
    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.tubes = []     # (pts, rad, sides, uvu)
        self.anchors = []   # (pos, dir, scale, tag, flat)

    def at(self, pts, rad, f):
        n = len(pts) - 1
        x = min(max(f, 0), 0.9999) * n
        i = int(x)
        t = x - i
        p = pts[i].lerp(pts[i + 1], t)
        d = (pts[i + 1] - pts[i]).normalized()
        r = rad[i] * (1 - t) + rad[i + 1] * t
        return p, d, r

    def anchor(self, p, d, s, tag, flat):
        self.anchors.append((Vector(p), Vector(d).normalized(), s, tag, flat))


def _perp(d, rng):
    a = d.cross(Vector((0, 0, 1)))
    if a.length < 1e-3:
        a = d.cross(Vector((1, 0, 0)))
    a.normalize()
    b = d.cross(a)
    ph = rng.uniform(0, TAU)
    return a * math.cos(ph) + b * math.sin(ph)


def grow(P, p, d, L, r0, lvl, levels, hscale=1.0):
    """Recursive branch growth.  Each level spec: segs,end,wander,up,grav,sides + child spec keys of the
    NEXT level (count,f,ang,L,rr,skip) + leaf list [(tag,mode,...)]."""
    rng = P.rng
    sp = levels[lvl]
    n = sp["segs"]
    step = L / n
    cur, dd = Vector(p), Vector(d).normalized()
    pts, rad = [cur.copy()], [r0]
    endr = r0 * sp.get("end", 0.3)
    for i in range(n):
        f = (i + 1) / n
        dd = dd + Vector((rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1))) * sp.get("wander", 0.12)
        dd.z += sp.get("up", 0.0) * (1 - f) * 0.5 - sp.get("grav", 0.0) * f * f
        dd.normalize()
        cur = cur + dd * step
        pts.append(cur.copy())
        rad.append((r0 + (endr - r0) * f) * (1 + sp.get("flare", 0.0) * math.exp(-cur.z / sp.get("flare_h", 1.2))))
    P.tubes.append((pts, rad, sp.get("sides", 5), sp.get("uvu", 1.0)))
    # leaves / flowers on this branch
    for cfg in sp.get("leaf", []):
        tag, mode = cfg["tag"], cfg["mode"]
        sc = cfg.get("scale", (0.9, 1.15))
        flat = cfg.get("flat", 0.5)
        if rng.random() > cfg.get("prob", 1.0) and mode == "tip":
            continue
        if mode == "tip":
            pp, dr, _ = P.at(pts, rad, 0.999)
            dr = (dr + Vector((0, 0, cfg.get("up", 0.0)))).normalized()
            P.anchor(pp, dr, rng.uniform(*sc), tag, flat)
        else:
            step_m = cfg["step"]
            ang = cfg.get("ang", (35, 65))
            f0, f1 = cfg.get("f", (0.3, 1.0))
            length = L
            k = 0
            s = f0 * length
            while s < f1 * length:
                pp, dr, _ = P.at(pts, rad, s / length)
                if rng.random() <= cfg.get("prob", 1.0):
                    sides = [1] if mode == "single" else [1, -1]
                    for sd in sides:
                        a = math.radians(rng.uniform(*ang))
                        if mode == "single":
                            perp = _perp(dr, rng)
                        else:
                            ph = k * math.pi / 2 + rng.gauss(0, 0.2)
                            ax = dr.cross(Vector((0, 0, 1)))
                            if ax.length < 1e-3:
                                ax = Vector((1, 0, 0))
                            ax.normalize()
                            ay = dr.cross(ax)
                            perp = (ax * math.cos(ph) + ay * math.sin(ph)) * sd
                        d2 = dr * math.cos(a) + perp * math.sin(a)
                        d2 = d2 + Vector((0, 0, cfg.get("up", 0.0)))
                        P.anchor(pp, d2, rng.uniform(*sc), tag, flat)
                k += 1
                s += step_m * rng.uniform(0.75, 1.25)
    # children
    if lvl + 1 < len(levels):
        nx = levels[lvl + 1]
        cnt = nx.get("count", 0)
        cnt = int(cnt * nx.get("cscale", 1.0) + rng.random()) if isinstance(cnt, (int, float)) else cnt
        for k in range(cnt):
            if rng.random() < nx.get("skip", 0.0):
                continue
            fr = nx["f"][0] + (nx["f"][1] - nx["f"][0]) * ((k + rng.random()) / max(cnt, 1)) if nx.get("spread", True) else rng.uniform(*nx["f"])
            pp, dr, rr = P.at(pts, rad, fr)
            a = math.radians(rng.uniform(*nx["ang"]))
            perp = _perp(dr, rng) if "az" not in nx else (lambda ph: (Vector((math.cos(ph), math.sin(ph), 0))))(nx["az"](k, rng))
            if "az" in nx:
                perp = (perp - dr * perp.dot(dr)).normalized()
            cd = dr * math.cos(a) + perp * math.sin(a)
            cL = rng.uniform(*nx["L"]) * hscale * (1 - nx.get("taperL", 0.0) * fr)
            grow(P, pp, cd, cL, max(rr * nx.get("rr", 0.5), 0.0012), lvl + 1, levels, hscale)
    return pts, rad


# ----------------------------------------------------------------------------- prototypes
_PROTOS = {}


def _proto(name, builder, nvar=3):
    """Return (collection, n) of hidden variant objects (cached by name, never linked to a scene)."""
    key = "plant_proto_" + name
    c = bpy.data.collections.get(key)
    if c:
        return c
    c = bpy.data.collections.new(key)
    for v in range(nvar):
        mb, mats = builder(random.Random(1000 + v * 37), v)
        me = mb.build(f"{key}_{v}", mats)
        ob = bpy.data.objects.new(f"{key}_{v}", me)
        c.objects.link(ob)
    return c


def _proto_sprig(mat_key, leaf, n, stem, ang=(40, 65), flat=0.5, terminal=True, rowjit=0.2):
    """Sprig along +Y with `n` leaves.  leaf(mb, o, M, rng, lid) draws one leaf (frame: Y along leaf)."""
    def b(rng, v):
        mb = MB()
        pts = [Vector((0, stem * k / 3, -0.01 * stem * k)) for k in range(4)]
        add_strip(mb, pts, [0.0035, 0.003, 0.0025, 0.002], 0.5)
        for i in range(n):
            t = (i + 1) / (n + (0 if terminal else 1))
            sd = 1 if i % 2 == 0 else -1
            o = Vector((0, stem * min(t, 1.0) * 0.95, 0))
            a = math.radians(rng.uniform(*ang))
            psi = (1 - flat) * rng.uniform(-math.pi, math.pi) + flat * rng.gauss(0, 0.2)
            dr = Vector((sd * math.sin(a), math.cos(a), 0))
            nr = Vector((0, 0, 1))
            R = Matrix.Rotation(psi, 3, "Y")
            dr, nr = R @ dr, R @ nr
            if terminal and i == n - 1:
                dr, o = Vector((0, 1, 0)), Vector((0, stem, -0.01 * stem))
            nr = (nr - dr * nr.dot(dr)).normalized()
            X = dr.cross(nr)
            M = Matrix((X, dr, nr)).transposed()
            leaf(mb, o, M, rng, rng.random())
        return mb, [M_(mat_key)]
    return b


def _L_oak(mb, o, M, rng, lid):
    add_leaf(mb, o, M, 0.15 * rng.uniform(.85, 1.15), 0.075, P_lobed(rng.choice([3.0, 3.5, 4.0]), 0.5, P_ovate(0.7, 0.8), rng.random()), lid,
             cols=3, rows=11, cup=0.2, fold=0.35, arch=0.28, ripple=0.05)


def _L_maple(mb, o, M, rng, lid):
    add_palmate(mb, o, M, 0.045 * rng.uniform(.85, 1.2), 3, 52, 26, 0.38, lid, serr=0.08, teeth=26, petiole=1.2)


def _L_jmaple(mb, o, M, rng, lid):
    add_palmate(mb, o, M, 0.034 * rng.uniform(.85, 1.2), 7, 24, 9, 0.18, lid, serr=0.03, teeth=40, petiole=0.55, N=64, cup=0.2)


def _L_birch(mb, o, M, rng, lid):
    add_leaf(mb, o, M, 0.062 * rng.uniform(.85, 1.15), 0.042, P_serrate(P_ovate(0.5, 0.7), 13, 0.35), lid, cols=3, rows=9, fold=0.25, arch=0.25, cup=0.1)


def _L_dogwood(mb, o, M, rng, lid):
    add_leaf(mb, o, M, 0.105 * rng.uniform(.85, 1.15), 0.062, P_ovate(0.85, 0.75), lid, cols=3, rows=9, fold=0.12, arch=0.3, cup=0.1, ripple=0.04)


def _L_small(L, W, p=(0.8, 0.8), fold=0.4, arch=0.1, rows=5):
    return lambda mb, o, M, rng, lid: add_leaf(mb, o, M, L * rng.uniform(.85, 1.15), W, P_ovate(*p), lid, cols=3, rows=rows, fold=fold, arch=arch, cup=0.1)


def _L_sweet(mb, o, M, rng, lid):
    add_leaf(mb, o, M, 0.075 * rng.uniform(.85, 1.15), 0.034, P_serrate(P_ovate(0.8, 0.8), 15, 0.18), lid, cols=3, rows=8, fold=0.25, arch=0.2)


def _tuft_builder(rng, v):
    mb = MB()
    nn = 108
    for k in range(nn // 3):
        # fascicle of 3 needles radiating from a node on a short twig stub
        ax = Vector((rng.gauss(0, 0.85), rng.uniform(0.25, 1.0), rng.gauss(0, 0.85))).normalized()
        o = Vector((rng.gauss(0, 0.03), rng.uniform(0, 0.2), rng.gauss(0, 0.03)))
        for j in range(3):
            d = (ax + Vector((rng.gauss(0, 0.2), rng.gauss(0, 0.2), rng.gauss(0, 0.2)))).normalized()
            add_needle(mb, o, d, rng.uniform(0.14, 0.21), 0.0065, rng.random())
    return mb, [M_("pine_needle")]


def _petal_cross(mb, c, M, s, lid, n=4, spread=0.25):
    for k in range(n):
        a = TAU * k / n + lid * 3
        d = M @ Vector((math.cos(a), math.sin(a), spread)).normalized()
        side = M @ Vector((-math.sin(a), math.cos(a), 0))
        i0 = len(mb.v)
        for p in (c, c + d * s * 0.5 + side * s * 0.28, c + d * s, c + d * s * 0.5 - side * s * 0.28):
            mb.vert(p, lid)
        mb.face((i0, i0 + 1, i0 + 2, i0 + 3), [(0.5, 0), (1, 0.5), (0.5, 1), (0, 0.5)])


def _panicle_builder(rng, v):
    mb = MB()
    H, Rb = 0.24, 0.075
    pts = [Vector((0, H * k / 3, 0)) for k in range(4)]
    add_strip(mb, pts, [0.006, 0.005, 0.004, 0.003], 0.5)
    for k in range(190):
        t = rng.random() ** 0.8
        y = H * t
        r = Rb * (1 - t) * math.sqrt(rng.random()) + 0.004
        a = rng.uniform(0, TAU)
        c = Vector((r * math.cos(a), y, r * math.sin(a)))
        M = _frame(Vector((math.cos(a) * 0.7, 0.4, math.sin(a) * 0.7)), Vector((0, 1, 0)))
        _petal_cross(mb, c, M, 0.028 * (1 - 0.35 * t), rng.random())
    return mb, [M_("hydrangea_panicle")]


def _mophead_builder(rng, v):
    mb = MB()
    R = 0.1
    add_strip(mb, [Vector((0, 0.1 * k / 3 - 0.02, 0)) for k in range(4)], [0.006] * 4, 0.5)
    for k in range(230):
        d = Vector((rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1)))
        d.normalize()
        if d.y < -0.35:
            d.y = -d.y * 0.5
            d.normalize()
        r = R * (0.88 + 0.12 * rng.random())
        c = Vector((0, 0.1, 0)) + d * r * Vector((1, 0.85, 1))
        _petal_cross(mb, c, _frame(d, Vector((0, 1, 0))), 0.04, rng.random(), spread=0.15)
    return mb, [M_("hydrangea_mop")]


def _azalea_flower(rng, v):
    mb = MB()
    for k in range(5):
        a = TAU * k / 5
        d = Vector((math.cos(a), 0.9, math.sin(a))).normalized()
        c = Vector((0, 0, 0))
        side = Vector((-math.sin(a), 0, math.cos(a)))
        i0 = len(mb.v)
        for p in (c, c + d * 0.02 + side * 0.014, c + d * 0.042, c + d * 0.02 - side * 0.014):
            mb.vert(p, 0.2 + 0.6 * rng.random() * (v > 0))
        mb.face((i0, i0 + 1, i0 + 2, i0 + 3), [(0.5, 0), (1, 0.5), (0.5, 1), (0, 0.5)])
    return mb, [M_("azalea_a")]


def _bract_flower(rng, v):
    mb = MB()
    for k in range(4):
        a = TAU * k / 4 + 0.4
        d = Vector((math.cos(a), math.sin(a), 0.08))
        M = _frame(d, Vector((0, 0, 1)))
        add_leaf(mb, Vector((0, 0, 0)), M, 0.055, 0.046, lambda t: math.sin(math.pi * t ** 0.7) ** 0.6 * (0.8 if t > 0.9 else 1), rng.random() * 0.3, cols=3, rows=5, cup=0.1, arch=0.1)
    return mb, [M_("dogwood_bract")]


def _raceme_builder(rng, v):
    mb = MB()
    Ln = 0.13
    pts = [Vector((0, Ln * k / 5, -0.02 * (k / 5) ** 2 * Ln * 4)) for k in range(6)]
    add_strip(mb, pts, [0.003] * 6, 0.5)
    for k in range(34):
        t = (k + rng.random()) / 34
        p = pts[min(int(t * 5), 4)].lerp(pts[min(int(t * 5) + 1, 5)], (t * 5) % 1)
        a = rng.uniform(0, TAU)
        d = Vector((math.cos(a), 0.3, math.sin(a)))
        _petal_cross(mb, p + d * 0.004, _frame(d, Vector((0, 1, 0))), 0.012 * (1 - 0.4 * t), rng.random(), spread=0.3)
    return mb, [M_("sweetspire_flower")]


def _boxwood_builder(rng, v):
    return _proto_sprig("boxwood_leaf", _L_small(0.022, 0.012, (0.7, 0.8), 0.5, 0.1, 4), 7, 0.035, (45, 75), 0.3)(rng, v)


def _hyd_leaf_single(mat, L, W, rows=9):
    def b(rng, v):
        mb = MB()
        M = Matrix.Identity(3)
        pts = [Vector((0, L * 0.25 * k / 3, -0.003 * k)) for k in range(4)]
        add_strip(mb, pts, [0.005, 0.0045, 0.004, 0.0035], 0.5)
        add_leaf(mb, Vector((0, L * 0.25, -0.009)), M, L * 0.8 * rng.uniform(.9, 1.1), W, P_serrate(P_ovate(0.55, 0.7), 14, 0.15), rng.random(), cols=3, rows=rows, fold=0.25, arch=0.35, cup=0.15, ripple=0.03)
        return mb, [M_(mat)]
    return b


def _oakhyd_leaf(rng, v):
    mb = MB()
    pts = [Vector((0, 0.04 * k / 3, -0.003 * k)) for k in range(4)]
    add_strip(mb, pts, [0.006, 0.005, 0.005, 0.004], 0.5)
    add_leaf(mb, Vector((0, 0.04, -0.009)), Matrix.Identity(3), 0.17 * rng.uniform(.9, 1.1), 0.15, P_lobed(2.5, 0.6, P_ovate(0.5, 0.6), 1.2 + rng.random()), rng.random(), cols=5, rows=14, fold=0.2, arch=0.35, cup=0.1, ripple=0.04)
    return mb, [M_("oakleaf_hyd_leaf")]


# ----------------------------------------------------------------------------- instancing modifier
def _gn_instancer(obj, layers, name):
    """layers: [(tag, collection)] -> GN modifier instancing collection variants on flagged vertices."""
    ng = bpy.data.node_groups.new(f"plant_gn_{name}", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = ng.nodes, ng.links
    gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")
    jn = N.new("GeometryNodeJoinGeometry")
    L.new(gi.outputs[0], jn.inputs[0])
    for tag, coll in layers:
        def na(nm, dt):
            n = N.new("GeometryNodeInputNamedAttribute")
            n.data_type = dt
            n.inputs["Name"].default_value = nm
            return n.outputs["Attribute"]
        ci = N.new("GeometryNodeCollectionInfo")
        ci.inputs["Collection"].default_value = coll
        ci.inputs["Separate Children"].default_value = True
        ci.inputs["Reset Children"].default_value = True
        e2r = N.new("FunctionNodeEulerToRotation")
        L.new(na(f"rot_{tag}", "FLOAT_VECTOR"), e2r.inputs["Euler"])
        io = N.new("GeometryNodeInstanceOnPoints")
        io.inputs["Pick Instance"].default_value = True
        L.new(gi.outputs[0], io.inputs["Points"])
        L.new(na(f"sel_{tag}", "FLOAT"), io.inputs["Selection"])
        L.new(ci.outputs[0], io.inputs["Instance"])
        L.new(na(f"var_{tag}", "FLOAT"), io.inputs["Instance Index"])
        L.new(e2r.outputs[0], io.inputs["Rotation"])
        L.new(na(f"scl_{tag}", "FLOAT"), io.inputs["Scale"])
        L.new(io.outputs[0], jn.inputs[0])
    L.new(jn.outputs[0], go.inputs[0])
    md = obj.modifiers.new("plant_instances", "NODES")
    md.node_group = ng
    return md


def _finish_woody(name, P, bark_mat, layers_protos, extra_mats=()):
    """Bake skeleton tubes + anchor vertices into one object and attach the instancer."""
    mb = MB()
    for pts, rad, sides, uvu in P.tubes:
        add_tube(mb, pts, rad, sides, uvu)
    n_tube = len(mb.v)
    tags = [t for t, _ in layers_protos]
    sel = {t: [0.0] * n_tube for t in tags}
    rot = {t: [(0.0, 0.0, 0.0)] * n_tube for t in tags}
    scl = {t: [1.0] * n_tube for t in tags}
    var = {t: [0.0] * n_tube for t in tags}
    nvars = {t: len(c.objects) for t, c in layers_protos}
    rng = P.rng
    for pos, d, s, tag, flat in P.anchors:
        if tag not in sel:
            continue
        mb.vert(pos, 0.0)
        M = _frame(d)
        roll = (1 - flat) * rng.uniform(0, TAU) + flat * rng.gauss(0, 0.35)
        e = (M @ Matrix.Rotation(roll, 3, "Y")).to_euler()
        for t in tags:
            on = t == tag
            sel[t].append(1.0 if on else 0.0)
            rot[t].append((e.x, e.y, e.z) if on else (0, 0, 0))
            scl[t].append(s if on else 1.0)
            var[t].append(float(rng.randrange(nvars[t])) if on else 0.0)
    for t in tags:
        mb.extra[f"sel_{t}"] = ("FLOAT", sel[t])
        mb.extra[f"rot_{t}"] = ("FLOAT_VECTOR", rot[t])
        mb.extra[f"scl_{t}"] = ("FLOAT", scl[t])
        mb.extra[f"var_{t}"] = ("FLOAT", var[t])
    me = mb.build(name, [bark_mat])
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    _gn_instancer(ob, layers_protos, name)
    return ob


# ----------------------------------------------------------------------------- trees
def _clamp(x, a, b):
    return max(a, min(b, x))


def _tree_oak(H, seed):
    P = Plant(seed)
    rng = P.rng
    k = H / 20.0
    TL = 0.34 * H
    r0 = _clamp(0.40 * k, 0.28, 0.55)
    sprig = {"tag": "leaf", "flat": 0.35}
    levels = [
        {"segs": 9, "end": 0.7, "wander": 0.05, "sides": 14, "uvu": 1.0, "flare": 0.55, "flare_h": 1.0},
        {"count": 9, "f": (0.4, 1.0), "ang": (28, 68), "L": (0.52, 0.78), "segs": 10, "end": 0.2, "wander": 0.14, "up": 0.5,
         "grav": 0.30, "rr": 0.62, "sides": 10, "uvu": 1.0, "az": lambda k_, r: k_ * 2.4 + r.gauss(0, 0.4)},
        {"count": 9, "f": (0.2, 0.95), "ang": (30, 65), "L": (0.17, 0.27), "segs": 7, "end": 0.15, "wander": 0.17, "up": 0.1, "grav": 0.28,
         "rr": 0.5, "skip": 0.12, "sides": 6},
        {"count": 8, "f": (0.12, 1), "ang": (35, 70), "L": (0.07, 0.12), "segs": 5, "end": 0.2, "wander": 0.22, "grav": 0.2, "rr": 0.5, "skip": 0.1,
         "sides": 4, "leaf": [dict(sprig, mode="tip", scale=(1.1, 1.6)), dict(sprig, mode="single", step=0.3, ang=(40, 80), f=(0.4, 0.9), scale=(1.0, 1.4))]},
        {"count": 5, "f": (0.1, 1), "ang": (35, 75), "L": (0.03, 0.055), "segs": 3, "end": 0.25, "wander": 0.2, "grav": 0.1, "rr": 0.45, "skip": 0.08, "sides": 3,
         "leaf": [dict(sprig, mode="tip", scale=(0.9, 1.35)), dict(sprig, mode="single", step=0.18, ang=(40, 80), f=(0.35, 0.9), scale=(0.9, 1.3))]},
    ]
    grow(P, Vector((0, 0, 0)), Vector((rng.gauss(0, 0.04), rng.gauss(0, 0.04), 1)), TL, r0, 0, levels, H)
    return P, "bark_oak", [("leaf", "oak_sprig")]


def _tree_pine(H, seed):
    P = Plant(seed)
    rng = P.rng
    r0 = _clamp(0.26 * H / 22, 0.18, 0.36)
    lv = [{"segs": 26, "end": 0.07, "wander": 0.012, "sides": 12, "uvu": 1.0}]
    pts, rad = grow(P, Vector((0, 0, 0)), Vector((0, 0, 1)), H, r0, 0, lv, H)
    # stub (dead) branches
    br = [{"segs": 7, "end": 0.15, "wander": 0.09, "up": 0.1, "grav": 0.55, "sides": 5, "uvu": 1.0},
          {"count": 1, "f": (0.3, 1), "ang": (50, 70), "L": (0.2, 0.3), "segs": 5, "end": 0.2, "wander": 0.12, "grav": 0.05, "rr": 0.5, "sides": 4,
           "leaf": [{"tag": "leaf", "mode": "tip", "flat": 0.0, "scale": (1.2, 1.7)}, {"tag": "leaf", "mode": "single", "step": 0.3, "ang": (30, 80), "f": (0.4, 0.95), "flat": 0.0, "scale": (1.0, 1.5)}]}]
    h = 0.5 * H
    while h < 0.97 * H:
        fr = h / H
        for j in range(rng.choice([4, 5])):
            az = rng.uniform(0, TAU)
            prof = math.sin(math.pi * _clamp((fr - 0.38) / 0.66, 0.05, 1.0)) ** 0.75
            Lb = (0.24 * H * prof + 0.4) * rng.uniform(0.7, 1.15)
            p, d, r = P.at(pts, rad, fr)
            el = math.radians(rng.uniform(-5, 18))
            dr = Vector((math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)))
            spec = [dict(br[0]), dict(br[1])]
            spec[0]["leaf"] = [{"tag": "leaf", "mode": "tip", "flat": 0.0, "scale": (1.3, 1.8)}]
            spec[1]["count"] = max(4, int(Lb * 3.2))
            spec[1]["L"] = (0.05 * Lb / 1.0 + 0.1, 0.22 * Lb / 1.0 + 0.4)
            spec[1]["L"] = tuple(x for x in spec[1]["L"])
            spec[1]["f"] = (0.2, 0.98)
            grow(P, p, dr, Lb, max(r * 0.28, 0.02), 0, spec, 1.0)
        h += rng.uniform(0.55, 0.95)
    # dead stubs low down
    h = 0.32 * H
    while h < 0.5 * H:
        az = rng.uniform(0, TAU)
        p, d, r = P.at(pts, rad, h / H)
        dr = Vector((math.cos(az), math.sin(az), rng.uniform(-0.2, 0.1)))
        P.tubes.append(([p, p + dr.normalized() * rng.uniform(0.15, 0.5)], [0.02, 0.008], 4, 1.0))
        h += rng.uniform(0.8, 1.6)
    return P, "bark_pine", [("leaf", "pine_tuft")]


def _tree_maple(H, seed, jap=False, dog=False, birch=False):
    P = Plant(seed)
    rng = P.rng
    k = H / 9.0
    sprig = {"tag": "leaf", "flat": 0.6}
    if birch:
        ns = rng.choice([3, 4, 5])
        r0 = _clamp(0.075 * H / 8, 0.05, 0.12)
        lv = [{"segs": 14, "end": 0.12, "wander": 0.05, "up": 0.02, "sides": 8, "uvu": 1.0},
              {"count": 13, "f": (0.28, 1), "ang": (35, 58), "L": (0.14, 0.26), "segs": 8, "end": 0.15, "wander": 0.12, "up": 0.08, "grav": 0.3, "rr": 0.4, "sides": 5,
               "az": lambda k_, r: k_ * 2.4 + r.gauss(0, 0.5)},
              {"count": 5, "f": (0.15, 1), "ang": (30, 65), "L": (0.045, 0.1), "segs": 5, "end": 0.18, "wander": 0.18, "grav": 0.4, "rr": 0.45, "skip": 0.1, "sides": 4,
               "leaf": [dict(sprig, mode="tip", flat=0.5, scale=(1.0, 1.4))]},
              {"count": 4, "f": (0.1, 1), "ang": (30, 70), "L": (0.02, 0.045), "segs": 3, "end": 0.2, "wander": 0.18, "grav": 0.4, "rr": 0.5, "skip": 0.1, "sides": 3,
               "leaf": [dict(sprig, mode="tip", flat=0.5, scale=(0.9, 1.4)), dict(sprig, mode="single", step=0.2, ang=(40, 80), f=(0.3, 0.9), scale=(0.9, 1.3))]}]
        for i in range(ns):
            a = TAU * i / ns + rng.uniform(-0.4, 0.4)
            lean = math.radians(rng.uniform(7, 17))
            b = Vector((math.cos(a), math.sin(a), 0)) * 0.12
            d = Vector((math.cos(a) * math.sin(lean), math.sin(a) * math.sin(lean), math.cos(lean)))
            grow(P, b, d, H * rng.uniform(0.88, 1.02), r0 * rng.uniform(0.7, 1.05), 0, lv, H)
        return P, "bark_birch", [("leaf", "birch_sprig")]
    if jap:
        ns = rng.choice([2, 3, 3, 4])
        lv = [{"segs": 6, "end": 0.45, "wander": 0.1, "up": 0.0, "sides": 7, "uvu": 1.0},
              {"count": 6, "f": (0.3, 1), "ang": (50, 85), "L": (0.35, 0.6), "segs": 7, "end": 0.2, "wander": 0.12, "up": 0.06, "grav": 0.42, "rr": 0.55, "sides": 5,
               "az": lambda k_, r: k_ * 2.4 + r.gauss(0, 0.4)},
              {"count": 8, "f": (0.15, 1), "ang": (40, 75), "L": (0.12, 0.2), "segs": 5, "end": 0.2, "wander": 0.15, "grav": 0.3, "rr": 0.5, "skip": 0.05, "sides": 4,
               "leaf": [dict(sprig, mode="tip", flat=0.85, scale=(1.0, 1.5))]},
              {"count": 6, "f": (0.1, 1), "ang": (40, 80), "L": (0.045, 0.08), "segs": 3, "end": 0.25, "wander": 0.15, "grav": 0.25, "rr": 0.5, "skip": 0.05, "sides": 3,
               "leaf": [dict(sprig, mode="tip", flat=0.85, scale=(1.0, 1.5)), dict(sprig, mode="single", step=0.16, ang=(40, 85), f=(0.2, 0.95), scale=(1.0, 1.5))]}]
        for i in range(ns):
            a = TAU * i / ns + rng.uniform(-0.5, 0.5)
            lean = math.radians(rng.uniform(15, 35))
            d = Vector((math.cos(a) * math.sin(lean), math.sin(a) * math.sin(lean), math.cos(lean)))
            grow(P, Vector((math.cos(a), math.sin(a), 0)) * 0.05, d, H * rng.uniform(0.28, 0.4), _clamp(0.04 * H / 3, 0.025, 0.06), 0, lv, H)
        return P, "bark_jmaple", [("leaf", "jmaple_sprig")]
    if dog:
        lv = [{"segs": 7, "end": 0.55, "wander": 0.07, "up": 0.0, "sides": 8, "uvu": 1.0},
              {"count": 10, "f": (0.3, 1), "ang": (62, 88), "L": (0.34, 0.58), "segs": 8, "end": 0.15, "wander": 0.1, "up": 0.5, "grav": 0.1, "rr": 0.5, "sides": 5,
               "az": lambda k_, r: k_ * 2.4 + r.gauss(0, 0.3)},
              {"count": 8, "f": (0.12, 1), "ang": (45, 80), "L": (0.1, 0.19), "segs": 5, "end": 0.2, "wander": 0.12, "up": 0.3, "rr": 0.5, "skip": 0.1, "sides": 4,
               "leaf": [dict(sprig, mode="tip", flat=0.95, scale=(1.2, 1.7)), dict(sprig, mode="single", step=0.16, ang=(50, 85), f=(0.25, 0.9), flat=0.95, scale=(1.1, 1.5))] + ([dict(tag="flower", mode="tip", flat=1.0, scale=(1.0, 1.4), up=0.0)] if OPTIONS["dogwood_bracts"] else [])},
              {"count": 5, "f": (0.1, 1), "ang": (40, 80), "L": (0.04, 0.08), "segs": 3, "end": 0.25, "wander": 0.12, "up": 0.2, "rr": 0.5, "skip": 0.1, "sides": 3,
               "leaf": [dict(sprig, mode="tip", flat=0.95, scale=(1.0, 1.4)), dict(sprig, mode="single", step=0.22, ang=(50, 85), f=(0.3, 0.9), flat=0.95, scale=(0.9, 1.3))]
               + ([dict(tag="flower", mode="tip", flat=1.0, scale=(1.0, 1.4), up=0.0)] if OPTIONS["dogwood_bracts"] else [])}]
        d0 = Vector((rng.gauss(0, 0.1), rng.gauss(0, 0.1), 1))
        grow(P, Vector((0, 0, 0)), d0, H * 0.42, _clamp(0.075 * H / 5, 0.04, 0.1), 0, lv, H)
        lay = [("leaf", "dogwood_sprig")]
        if OPTIONS["dogwood_bracts"]:
            lay.append(("flower", "dogwood_bract"))
        return P, "bark_dogwood", lay
    # red maple
    r0 = _clamp(0.14 * k, 0.07, 0.22)
    lv = [{"segs": 7, "end": 0.7, "wander": 0.05, "up": 0.0, "sides": 10, "uvu": 1.0},
          {"count": 6, "f": (0.5, 1.0), "ang": (22, 50), "L": (0.42, 0.62), "segs": 9, "end": 0.12, "wander": 0.13, "up": 0.28, "grav": 0.12, "rr": 0.5, "sides": 7,
           "az": lambda k_, r: k_ * 2.4 + r.gauss(0, 0.4)},
          {"count": 8, "f": (0.2, 0.95), "ang": (28, 58), "L": (0.14, 0.24), "segs": 6, "end": 0.15, "wander": 0.15, "up": 0.12, "grav": 0.12, "rr": 0.5, "skip": 0.1, "sides": 5},
          {"count": 6, "f": (0.12, 1), "ang": (30, 65), "L": (0.05, 0.1), "segs": 4, "end": 0.2, "wander": 0.2, "grav": 0.12, "rr": 0.5, "skip": 0.1, "sides": 4,
           "leaf": [dict(sprig, mode="tip", flat=0.55, scale=(1.0, 1.5))]},
          {"count": 4, "f": (0.1, 1), "ang": (35, 75), "L": (0.02, 0.045), "segs": 3, "end": 0.25, "wander": 0.18, "grav": 0.08, "rr": 0.45, "skip": 0.08, "sides": 3,
           "leaf": [dict(sprig, mode="tip", flat=0.55, scale=(1.0, 1.5)), dict(sprig, mode="single", step=0.25, ang=(40, 80), f=(0.3, 0.9), flat=0.55, scale=(0.9, 1.4))]}]
    grow(P, Vector((0, 0, 0)), Vector((rng.gauss(0, 0.05), rng.gauss(0, 0.05), 1)), 0.34 * H, r0, 0, lv, H)
    return P, "bark_maple", [("leaf", "maple_sprig")]


def _L_magnolia(mb, o, M, rng, lid):
    add_leaf(mb, o, M, 0.15 * rng.uniform(.85, 1.15), 0.065, P_ovate(0.85, 0.85), lid, cols=3, rows=7, fold=0.3, arch=0.18, cup=0.1)


def _L_holly(mb, o, M, rng, lid):
    add_leaf(mb, o, M, 0.075 * rng.uniform(.85, 1.15), 0.038, P_serrate(P_ovate(0.8, 0.8), 6, 0.6), lid, cols=3, rows=8, fold=0.35, arch=0.15, cup=0.2)


def _L_redbud(mb, o, M, rng, lid):
    add_leaf(mb, o, M, 0.1 * rng.uniform(.85, 1.15), 0.1, P_ovate(0.48, 0.7), lid, cols=5, rows=7, fold=0.1, arch=0.2, cup=0.15)


def _holly_builder(rng, v):
    mb, mats = _proto_sprig("holly_leaf", _L_holly, 8, 0.1, (40, 75), 0.5)(rng, v)
    for k in range(4):
        c = Vector((rng.gauss(0, 0.02), rng.uniform(0.02, 0.09), rng.gauss(-0.012, 0.01)))
        for j in range(3):
            q = c + Vector((rng.gauss(0, 0.007), rng.gauss(0, 0.007), rng.gauss(0, 0.007)))
            s_ = 0.0055
            i0 = len(mb.v)
            for p in (q + Vector((0, 0, s_)), q + Vector((s_, 0, 0)), q + Vector((0, s_, 0)), q - Vector((s_, 0, 0)), q + Vector((0, -s_, 0)), q - Vector((0, 0, s_))):
                mb.vert(p, rng.random())
            for f_ in ((0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 1), (5, 2, 1), (5, 3, 2), (5, 4, 3), (5, 1, 4)):
                mb.face([i0 + i for i in f_], [(0.5, 0.5)] * 3, 1)
    return mb, mats + [M_("holly_berry")]


def _crypto_builder(rng, v):
    mb = MB()
    add_strip(mb, [Vector((0, 0.3 * k / 4, 0)) for k in range(5)], [0.004] * 5, 0.5)
    for k in range(110):
        t = rng.uniform(0.03, 1.0)
        o = Vector((0, 0.3 * t, 0))
        a = rng.uniform(0, TAU)
        d = Vector((math.cos(a) * 0.8, 0.55, math.sin(a) * 0.8)).normalized()
        add_needle(mb, o, d, rng.uniform(0.035, 0.07) * (1.2 - 0.5 * t), 0.006, rng.random(), 0.1)
    return mb, [M_("crypto_needle")]


def _magnolia_flower(rng, v):
    mb = MB()
    for ring_, (n, tilt, ln) in enumerate([(6, 0.9, 0.1), (6, 0.55, 0.11), (4, 0.25, 0.09)]):
        for k in range(n):
            a = TAU * (k + 0.5 * ring_) / n + rng.gauss(0, 0.1)
            d = Vector((math.cos(a) * math.cos(tilt), math.sin(a) * math.cos(tilt), math.sin(tilt)))
            M = _frame(d, Vector((0, 0, 1)))
            add_leaf(mb, Vector((0, 0, 0)), M, ln, ln * 0.55, P_ovate(0.7, 0.8), rng.random(), cols=3, rows=5, cup=0.5, arch=-0.25)
    return mb, [M_("magnolia_flower")]


_SPRIGS = {
    "magnolia_sprig": lambda: _proto("magnolia_sprig", _proto_sprig("magnolia_leaf", _L_magnolia, 6, 0.22, (35, 60), 0.6), 3),
    "holly_sprig": lambda: _proto("holly_sprig", _holly_builder, 3),
    "redbud_sprig": lambda: _proto("redbud_sprig", _proto_sprig("redbud_leaf", _L_redbud, 5, 0.18, (40, 65), 0.8), 3),
    "crypto_tuft": lambda: _proto("crypto_tuft", _crypto_builder, 3),
    "magnolia_flower": lambda: _proto("magnolia_flower", _magnolia_flower, 2),
    "oak_sprig": lambda: _proto("oak_sprig", _proto_sprig("oak_leaf", _L_oak, 11, 0.34, (40, 70), 0.3)),
    "pine_tuft": lambda: _proto("pine_tuft", _tuft_builder),
    "maple_sprig": lambda: _proto("maple_sprig", _proto_sprig("maple_leaf", _L_maple, 4, 0.12, (40, 60), 0.6)),
    "birch_sprig": lambda: _proto("birch_sprig", _proto_sprig("birch_leaf", _L_birch, 6, 0.14, (40, 65), 0.5)),
    "jmaple_sprig": lambda: _proto("jmaple_sprig", _proto_sprig("jmaple_leaf", _L_jmaple, 5, 0.09, (35, 60), 0.85)),
    "dogwood_sprig": lambda: _proto("dogwood_sprig", _proto_sprig("dogwood_leaf", _L_dogwood, 6, 0.16, (45, 70), 0.9)),
    "dogwood_bract": lambda: _proto("dogwood_bract", _bract_flower, 2),
    "hyd_panicle": lambda: _proto("hyd_panicle", _panicle_builder, 3),
    "hyd_mophead": lambda: _proto("hyd_mophead", _mophead_builder, 3),
    "azalea_flower": lambda: _proto("azalea_flower", _azalea_flower, 2),
    "raceme": lambda: _proto("raceme", _raceme_builder, 3),
    "boxwood_sprig": lambda: _proto("boxwood_sprig", _boxwood_builder, 3),
    "inkberry_sprig": lambda: _proto("inkberry_sprig", _proto_sprig("inkberry_leaf", _L_small(0.03, 0.011, (0.7, 0.9), 0.35, 0.1, 4), 6, 0.06, (35, 60), 0.3), 3),
    "azalea_sprig": lambda: _proto("azalea_sprig", _proto_sprig("azalea_leaf", _L_small(0.045, 0.02, (0.8, 0.9), 0.3, 0.2, 5), 5, 0.06, (35, 65), 0.35), 3),
    "sweet_leaf": lambda: _proto("sweet_leaf", _proto_sprig("sweetspire_leaf", _L_sweet, 1, 0.01, (0, 1), 1.0), 3),
    "hyd_leaf": lambda: _proto("hyd_leaf", _hyd_leaf_single("hydrangea_leaf", 0.17, 0.11), 3),
    "oakhyd_leaf": lambda: _proto("oakhyd_leaf", _oakhyd_leaf, 3),
}


def _tree_evergreen(kind, H, seed):
    P = Plant(seed)
    rng = P.rng
    OPTIONS.setdefault("magnolia_flowers", True)
    if kind == "cryptomeria":
        r0 = _clamp(0.2 * H / 10, 0.1, 0.35)
        pts, rad = grow(P, Vector((0, 0, 0)), Vector((0, 0, 1)), H, r0, 0, [{"segs": 18, "end": 0.05, "wander": 0.01, "sides": 10, "flare": 0.4, "flare_h": 0.6}], H)
        br = [{"segs": 6, "end": 0.15, "wander": 0.07, "up": 0.25, "grav": 0.5, "sides": 4,
               "leaf": [{"tag": "leaf", "mode": "tip", "flat": 0.0, "scale": (1.5, 2.1)}, {"tag": "leaf", "mode": "single", "step": 0.07, "ang": (35, 80), "f": (0.15, 0.95), "flat": 0.0, "scale": (1.4, 2.0)}]},
              {"count": 6, "f": (0.25, 0.98), "ang": (40, 70), "L": (0.12, 0.35), "segs": 3, "end": 0.2, "wander": 0.1, "grav": 0.25, "rr": 0.4, "sides": 3,
               "leaf": [{"tag": "leaf", "mode": "tip", "flat": 0.0, "scale": (1.0, 1.5)}, {"tag": "leaf", "mode": "single", "step": 0.09, "ang": (35, 80), "f": (0.3, 0.9), "flat": 0.0, "scale": (1.3, 1.8)}]}]
        h = 0.04 * H
        while h < 0.985 * H:
            fr = h / H
            Lb = 0.3 * H * (1 - fr) ** 0.85 + 0.2
            for j in range(6):
                az = rng.uniform(0, TAU)
                p, d, r = P.at(pts, rad, fr)
                el = math.radians(rng.uniform(-8, 22) + 20 * fr)
                dr = Vector((math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)))
                spec = [dict(br[0]), dict(br[1])]
                spec[1]["count"] = max(4, int(Lb * 7))
                grow(P, p, dr, Lb * rng.uniform(0.75, 1.1), max(r * 0.22, 0.012), 0, spec, 1.0)
            h += rng.uniform(0.22, 0.32) * (H / 10) ** 0.5
        return P, "bark_pine", [("leaf", "crypto_tuft")]
    sprig = {"tag": "leaf", "flat": 0.6}
    if kind == "redbud":
        lv = [{"segs": 7, "end": 0.35, "wander": 0.08, "up": 0.2, "sides": 8, "uvu": 1.0},
              {"count": 8, "f": (0.25, 1), "ang": (22, 50), "L": (0.38, 0.6), "segs": 7, "end": 0.15, "wander": 0.1, "up": 0.3, "grav": 0.15, "rr": 0.5, "sides": 5,
               "az": lambda k_, r: k_ * 2.4 + r.gauss(0, 0.4)},
              {"count": 9, "f": (0.15, 1), "ang": (28, 58), "L": (0.14, 0.24), "segs": 5, "end": 0.2, "wander": 0.14, "up": 0.1, "grav": 0.1, "rr": 0.5, "skip": 0.05, "sides": 4},
              {"count": 7, "f": (0.1, 1), "ang": (30, 70), "L": (0.05, 0.1), "segs": 3, "end": 0.25, "wander": 0.15, "grav": 0.1, "rr": 0.5, "sides": 3,
               "leaf": [dict(sprig, mode="tip", scale=(1.2, 1.7)), dict(sprig, mode="single", step=0.16, ang=(40, 80), f=(0.25, 0.95), scale=(1.1, 1.5))]}]
        for i in range(3):
            a = TAU * i / 3 + rng.uniform(-0.4, 0.4)
            lean = math.radians(rng.uniform(10, 22))
            d = Vector((math.cos(a) * math.sin(lean), math.sin(a) * math.sin(lean), math.cos(lean)))
            grow(P, Vector((math.cos(a), math.sin(a), 0)) * 0.1, d, H * rng.uniform(0.4, 0.55), _clamp(0.06 * H / 6, 0.04, 0.09), 0, lv, H)
        return P, "bark_maple", [("leaf", "redbud_sprig")]
    holly = kind == "holly"
    r0 = _clamp((0.1 if holly else 0.13) * H / 6, 0.06, 0.2)
    lf = lambda st: [dict(sprig, mode="tip", flat=0.5, scale=(1.1, 1.6))] + ([dict(sprig, mode="single", step=st, ang=(40, 80), f=(0.2, 0.95), flat=0.5, scale=(1.0, 1.5))] if st else [])
    flw = [dict(tag="flower", mode="tip", flat=1.0, up=0.0, scale=(1.0, 1.3), prob=0.12)] if (not holly and OPTIONS["magnolia_flowers"]) else []
    lv = [{"segs": 10, "end": 0.35, "wander": 0.03, "sides": 9, "uvu": 1.0, "flare": 0.3, "flare_h": 0.5},
          {"count": 30 if holly else 22, "f": (0.12 if holly else 0.2, 0.98), "ang": (38, 68) if holly else (22, 55), "L": (0.28, 0.42) if holly else (0.3, 0.42),
           "taperL": 0.75 if holly else 0.45, "segs": 6, "end": 0.18, "wander": 0.07, "up": 0.3, "grav": 0.2, "rr": 0.5, "sides": 5,
           "az": lambda k_, r: k_ * 2.4 + r.gauss(0, 0.3)},
          {"count": 8, "f": (0.1, 1), "ang": (30, 65), "L": (0.07, 0.12), "segs": 4, "end": 0.2, "wander": 0.12, "up": 0.1, "grav": 0.1, "rr": 0.5, "sides": 4,
           "leaf": lf(0.1)},
          {"count": 6, "f": (0.1, 1), "ang": (30, 70), "L": (0.03, 0.06), "segs": 3, "end": 0.25, "wander": 0.12, "rr": 0.5, "sides": 3,
           "leaf": lf(0.1) + flw}]
    grow(P, Vector((0, 0, 0)), Vector((rng.gauss(0, 0.02), rng.gauss(0, 0.02), 1)), H * (0.92 if holly else 0.7), r0, 0, lv, H)
    if holly:
        return P, "bark_maple", [("leaf", "holly_sprig")]
    lay = [("leaf", "magnolia_sprig")] + ([("flower", "magnolia_flower")] if OPTIONS["magnolia_flowers"] else [])
    return P, "bark_maple", lay


def make_tree(kind: str, height: float, seed: int = 0):
    """Build a tree of the given kind and total height (m).  Origin at trunk base centre."""
    if kind == "oak":
        P, bark, lay = _tree_oak(height, seed)
    elif kind == "pine":
        P, bark, lay = _tree_pine(height, seed)
    elif kind == "maple":
        P, bark, lay = _tree_maple(height, seed)
    elif kind == "river_birch":
        P, bark, lay = _tree_maple(height, seed, birch=True)
    elif kind == "japanese_maple":
        P, bark, lay = _tree_maple(height, seed, jap=True)
    elif kind == "dogwood":
        P, bark, lay = _tree_maple(height, seed, dog=True)
    elif kind in ("cryptomeria", "magnolia", "holly", "redbud"):
        P, bark, lay = _tree_evergreen(kind, height, seed)
    else:
        raise ValueError(f"unknown tree kind {kind!r}")
    layers = [(t, _SPRIGS[k]()) for t, k in lay]
    return _finish_woody(f"tree_{kind}_{seed}", P, M_(bark), layers)


# ----------------------------------------------------------------------------- shrubs
def _stems(P, n, H, tilt, r0, lv, L=(0.85, 1.05), rad=0.06, ang0=None):
    rng = P.rng
    for i in range(n):
        a = (ang0 if ang0 is not None else rng.uniform(0, TAU)) + TAU * i / n
        t = math.radians(rng.uniform(*tilt))
        d = Vector((math.cos(a) * math.sin(t), math.sin(a) * math.sin(t), math.cos(t)))
        b = Vector((math.cos(a), math.sin(a), 0)) * rng.uniform(0, rad)
        grow(P, b, d, H * rng.uniform(*L), r0 * rng.uniform(0.8, 1.2), 0, lv, H)


def _shell(P, n, rx, rz, ctr_z, tag, flat, scale, rng, top_only=False, inner=(0.82, 1.0), cut=-0.25):
    """Anchors on a dome/ellipsoid shell, pointing outward."""
    for _ in range(n):
        while True:
            d = Vector((rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1))).normalized()
            if d.z > cut:
                break
        k = rng.uniform(*inner)
        p = Vector((d.x * rx * k, d.y * rx * k, ctr_z + d.z * rz * k))
        p.z = max(p.z, 0.03)
        P.anchor(p, d + Vector((0, 0, 0.15)), rng.uniform(*scale), tag, flat)


def _shrub_woody(kind, H, seed):
    P = Plant(seed)
    rng = P.rng
    layers = []
    if kind == "oakleaf_hydrangea":
        lf = {"tag": "leaf", "flat": 0.9, "mode": "pair", "step": 0.055, "ang": (55, 80), "f": (0.08, 0.97), "up": 0.2, "scale": (0.75, 1.25)}
        fl = {"tag": "flower", "mode": "tip", "up": 0.9, "flat": 0.0, "scale": (0.85, 1.25), "prob": 1.0 if OPTIONS["hydrangea_flowers"] else 0.0}
        lv = [{"segs": 9, "end": 0.5, "wander": 0.07, "up": 0.3, "grav": 0.4, "sides": 5, "leaf": [lf, fl]},
              {"count": 5, "f": (0.3, 0.85), "ang": (40, 65), "L": (0.12, 0.25), "segs": 4, "end": 0.5, "wander": 0.08, "up": 0.2, "grav": 0.2, "rr": 0.5, "sides": 4, "leaf": [lf, fl]}]
        _stems(P, 16, H, (8, 38), 0.012, lv, (0.75, 1.0), 0.2)
        layers = [("leaf", "oakhyd_leaf")] + ([("flower", "hyd_panicle")] if OPTIONS["hydrangea_flowers"] else [])
        bark = "bark_shrub"
    elif kind == "hydrangea_ball":
        lf = {"tag": "leaf", "flat": 0.9, "mode": "pair", "step": 0.05, "ang": (55, 80), "f": (0.06, 0.95), "up": 0.25, "scale": (0.8, 1.25)}
        fl = {"tag": "flower", "mode": "tip", "up": 0.0, "flat": 0.0, "scale": (0.85, 1.2), "prob": 1.0 if OPTIONS["hydrangea_flowers"] else 0.0}
        lv = [{"segs": 8, "end": 0.5, "wander": 0.05, "up": 0.0, "grav": 0.08, "sides": 5, "leaf": [lf, fl]},
              {"count": 2, "f": (0.45, 0.85), "ang": (25, 45), "L": (0.1, 0.2), "segs": 3, "end": 0.5, "wander": 0.05, "up": 0.1, "rr": 0.6, "sides": 4, "leaf": [lf, fl]}]
        _stems(P, 20, H, (6, 34), 0.011, lv, (0.78, 1.0), 0.25)
        layers = [("leaf", "hyd_leaf")] + ([("flower", "hyd_mophead")] if OPTIONS["hydrangea_flowers"] else [])
        bark = "bark_shrub"
    elif kind == "inkberry":
        lf = {"tag": "leaf", "flat": 0.2, "mode": "single", "step": 0.028, "ang": (30, 70), "f": (0.12, 1.0), "scale": (1.0, 1.5)}
        lv = [{"segs": 7, "end": 0.45, "wander": 0.05, "up": 0.0, "sides": 4, "leaf": [lf, dict(lf, mode="tip")]},
              {"count": 5, "f": (0.3, 0.95), "ang": (25, 50), "L": (0.08, 0.2), "segs": 3, "end": 0.4, "wander": 0.08, "rr": 0.5, "sides": 3,
               "leaf": [dict(lf, step=0.045, f=(0.1, 1.0)), dict(lf, mode="tip")]}]
        _stems(P, 28, H, (0, 22), 0.006, lv, (0.75, 1.0), 0.2)
        layers = [("leaf", "inkberry_sprig")]
        bark = "bark_shrub"
    elif kind == "sweetspire":
        lf = {"tag": "leaf", "flat": 0.9, "mode": "single", "step": 0.04, "ang": (45, 75), "f": (0.08, 1.0), "scale": (0.85, 1.3), "up": 0.1}
        fl = {"tag": "flower", "mode": "tip", "up": -0.1, "flat": 0.0, "scale": (0.8, 1.3), "prob": 1.0 if OPTIONS["sweetspire_flowers"] else 0.0}
        lv = [{"segs": 9, "end": 0.4, "wander": 0.05, "up": 0.35, "grav": 0.55, "sides": 4, "leaf": [lf, dict(lf, mode="tip"), fl]},
              {"count": 3, "f": (0.4, 0.9), "ang": (35, 60), "L": (0.12, 0.25), "segs": 4, "end": 0.4, "wander": 0.06, "grav": 0.3, "rr": 0.5, "sides": 3, "leaf": [lf, fl]}]
        _stems(P, 20, H, (14, 42), 0.006, lv, (0.8, 1.1), 0.12)
        layers = [("leaf", "sweet_leaf")] + ([("flower", "raceme")] if OPTIONS["sweetspire_flowers"] else [])
        bark = "bark_shrub"
    elif kind == "boxwood":
        lv = [{"segs": 5, "end": 0.4, "wander": 0.1, "sides": 4}]
        _stems(P, 12, H * 0.8, (0, 35), 0.004, lv, (0.6, 1.0), 0.12)
        rx = H * 0.62
        _shell(P, int(3000 * H * H) + 400, rx, H * 0.55, H * 0.42, "leaf", 0.25, (0.9, 1.4), rng)
        layers = [("leaf", "boxwood_sprig")]
        bark = "bark_shrub"
    elif kind == "azalea":
        lv = [{"segs": 6, "end": 0.4, "wander": 0.12, "sides": 4}]
        _stems(P, 14, H * 0.75, (5, 45), 0.006, lv, (0.5, 1.0), 0.1)
        rx = H * 0.62
        _shell(P, int(2000 * H * H) + 300, rx, H * 0.55, H * 0.45, "leaf", 0.3, (1.0, 1.5), rng)
        if OPTIONS["azalea_flowers"]:
            _shell(P, int(600 * H * H) + 120, rx * 1.05, H * 0.58, H * 0.45, "flower", 0.2, (0.9, 1.4), rng, inner=(0.93, 1.05), cut=-0.05)
        layers = [("leaf", "azalea_sprig")] + ([("flower", "azalea_flower")] if OPTIONS["azalea_flowers"] else [])
        bark = "bark_shrub"
    else:
        raise ValueError(kind)
    lay = [(t, _SPRIGS[k]()) for t, k in layers]
    return _finish_woody(f"shrub_{kind}_{seed}", P, M_(bark), lay)


def _direct(name, mb, mats):
    me = mb.build(name, mats)
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    return ob


def _shrub_hosta(H, seed):
    rng = random.Random(seed)
    mb = MB()
    n = 17
    for i in range(n):
        a = i * 2.39996 + rng.gauss(0, 0.15)
        f = (i + 1) / n
        tilt = math.radians(rng.uniform(55, 80) - 25 * (1 - f))
        Lh = H * 0.82 * rng.uniform(0.75, 1.0) * (0.55 + 0.45 * f ** 0.3) / 0.4 * 0.4 * 2.2 * 0.5 * 1.0
        Lh = 0.31 * (H / 0.4) * rng.uniform(0.75, 1.0) * (0.6 + 0.4 * f)
        d = Vector((math.cos(a) * math.sin(tilt), math.sin(a) * math.sin(tilt), math.cos(tilt)))
        M = _frame(d)
        o = Vector((math.cos(a), math.sin(a), 0)) * 0.015
        pet = [o + d * Lh * 0.45 * k / 3 for k in range(4)]
        add_strip(mb, pet, [0.012] * 4, 0.3, Vector((0, 0, 1)))
        add_leaf(mb, pet[-1], M, Lh * 0.9, Lh * 0.62, lambda t: math.sin(math.pi * t ** 0.6) ** 0.7, rng.random(), cols=7, rows=11,
                 cup=0.42, fold=0.1, arch=0.35, ripple=0.012)
    mat = M_("hosta_blue" if seed % 2 == 0 else "hosta_var")
    return _direct(f"shrub_hosta_{seed}", mb, [mat])


def _fern_frond(mb, o, d, L, rng, lid, curl=0.7):
    M0 = _frame(d)
    # rachis path (arcs outward and down)
    n = 16
    pts = []
    pos = Vector(o)
    dd = Vector(d).normalized()
    for k in range(n + 1):
        pts.append(pos.copy())
        t = k / n
        dd = (dd + Vector((0, 0, -curl * 0.1 * t))).normalized()
        pos = pos + dd * (L / n)
    add_strip(mb, pts, [0.004 * (1 - 0.8 * k / n) for k in range(n + 1)], 0.5)
    tg = pts[-1] - pts[0]
    side0 = tg.cross(Vector((0, 0, 1))).normalized()
    for k in range(2, n + 1):
        t = k / n
        tan = (pts[min(k + 1, n)] - pts[k - 1]).normalized()
        pl = L * 0.2 * (math.sin(math.pi * (0.12 + 0.88 * t) ** 0.9) ** 0.8) * 0.9 + 0.01
        for sd in (1, -1):
            dr = (side0 * sd * 0.92 + tan * 0.45).normalized()
            nr = Vector((0, 0, 1)) + side0.cross(tan) * 0
            nr = (nr - dr * nr.dot(dr)).normalized()
            X = dr.cross(nr)
            add_leaf(mb, pts[k], Matrix((X, dr, nr)).transposed(), pl, pl * 0.3, lambda u: math.sin(math.pi * u ** 0.75) ** 0.7, lid + sd * 0.05,
                     cols=3, rows=3, fold=0.2, arch=0.25)


def _shrub_fern(H, seed):
    rng = random.Random(seed)
    mb = MB()
    n = 15
    for i in range(n):
        a = i * 2.39996 + rng.gauss(0, 0.1)
        t = math.radians(rng.uniform(35, 62))
        d = Vector((math.cos(a) * math.sin(t), math.sin(a) * math.sin(t), math.cos(t)))
        _fern_frond(mb, Vector((math.cos(a), math.sin(a), 0)) * 0.02, d, rng.uniform(0.78, 1.0) * H * 1.15, rng, rng.random())
    return _direct(f"shrub_fern_{seed}", mb, [M_("fern")])


def _shrub_grass(kind, H, seed):
    rng = random.Random(seed)
    mb = MB()
    mats = [M_({"forest_grass": "forest_grass", "switchgrass": "switchgrass", "liriope": "liriope"}[kind])]
    if kind == "forest_grass":
        for i in range(110):
            a = rng.uniform(0, TAU)
            r = rng.uniform(0, 0.07)
            Lb = H * rng.uniform(0.75, 1.15)
            add_blade(mb, Vector((math.cos(a) * r, math.sin(a) * r, 0)), a + rng.gauss(0, 0.3), math.radians(rng.uniform(12, 50)), math.radians(rng.uniform(55, 95)),
                      Lb, rng.uniform(0.007, 0.011), rng.random(), 6, rng.gauss(0, 0.5))
    elif kind == "liriope":
        for i in range(85):
            a = rng.uniform(0, TAU)
            r = rng.uniform(0, 0.05)
            add_blade(mb, Vector((math.cos(a) * r, math.sin(a) * r, 0)), a + rng.gauss(0, 0.3), math.radians(rng.uniform(10, 45)), math.radians(rng.uniform(40, 80)),
                      H * rng.uniform(0.85, 1.2), rng.uniform(0.008, 0.013), rng.random(), 6, rng.gauss(0, 0.4))
        if OPTIONS["liriope_spikes"]:
            mats.append(M_("liriope_flower"))
            mats.append(M_("stem_green"))
            for i in range(14):
                a = rng.uniform(0, TAU)
                r = rng.uniform(0.0, 0.07)
                b = Vector((math.cos(a) * r, math.sin(a) * r, 0))
                tl = math.radians(rng.uniform(5, 18))
                Hs = H * rng.uniform(0.75, 1.0)
                dd = Vector((math.cos(a) * math.sin(tl), math.sin(a) * math.sin(tl), math.cos(tl)))
                add_strip(mb, [b + dd * Hs * k / 4 for k in range(5)], [0.004] * 5, 0.5, Vector((0, 1, 0)))
                for fi in range(26):
                    t = 0.55 + 0.45 * fi / 26
                    c = b + dd * Hs * t
                    th = rng.uniform(0, TAU)
                    c = c + Vector((math.cos(th), math.sin(th), 0)) * 0.006
                    s = 0.0085
                    i0 = len(mb.v)
                    for p in (c + Vector((0, 0, s)), c + Vector((s, 0, 0)), c - Vector((0, 0, s)), c - Vector((s, 0, 0))):
                        mb.vert(p, rng.random())
                    mb.face((i0, i0 + 1, i0 + 2, i0 + 3), [(0.5, 0), (1, 0.5), (0.5, 1), (0, 0.5)], 1)
    else:  # switchgrass
        mats.append(M_("switch_head"))
        for i in range(160):
            a = rng.uniform(0, TAU)
            r = rng.uniform(0, 0.08)
            add_blade(mb, Vector((math.cos(a) * r, math.sin(a) * r, 0)), a + rng.gauss(0, 0.3), math.radians(rng.uniform(2, 14)), math.radians(rng.uniform(15, 55)),
                      H * rng.uniform(0.55, 0.85), rng.uniform(0.009, 0.014), rng.random(), 6, rng.gauss(0, 0.5))
        if OPTIONS["switchgrass_heads"]:
            for i in range(26):
                a = rng.uniform(0, TAU)
                r = rng.uniform(0, 0.08)
                b = Vector((math.cos(a) * r, math.sin(a) * r, 0))
                tl = math.radians(rng.uniform(1, 12))
                Hs = H * rng.uniform(0.85, 1.0)
                dd = Vector((math.cos(a) * math.sin(tl), math.sin(a) * math.sin(tl), math.cos(tl)))
                top = b + dd * Hs
                add_strip(mb, [b + dd * Hs * k / 5 for k in range(6)], [0.003] * 6, 0.9, Vector((0, 1, 0)))
                ph = H * 0.3
                for tier in range(5):
                    ty = top - dd * ph * (tier / 5) * 0.9
                    for br in range(6):
                        ba = rng.uniform(0, TAU)
                        out = Vector((math.cos(ba), math.sin(ba), 0))
                        bl = ph * (0.28 + 0.1 * math.sin(math.pi * (tier + 0.5) / 5)) * rng.uniform(0.7, 1.2)
                        bp = [ty + out * bl * (k / 3) ** 1.2 + Vector((0, 0, 1)) * bl * 0.25 * (k / 3) - Vector((0, 0, 1)) * bl * 0.55 * (k / 3) ** 3 for k in range(4)]
                        add_strip(mb, bp, [0.0012] * 4, 0.9, Vector((0, 0, 1)))
                        for sk in (2, 3):
                            c = bp[sk]
                            i0 = len(mb.v)
                            tdir = (bp[3] - bp[2]).normalized()
                            sd = tdir.cross(Vector((0, 0, 1))).normalized() * 0.0014
                            for p in (c, c + sd + tdir * 0.003, c + tdir * 0.009, c - sd + tdir * 0.003):
                                mb.vert(p, rng.random())
                            mb.face((i0, i0 + 1, i0 + 2, i0 + 3), [(0.5, 0), (1, 0.5), (0.5, 1), (0, 0.5)], 1)
    return _direct(f"shrub_{kind}_{seed}", mb, mats)


def make_shrub(kind: str, size: float, seed: int = 0):
    """Build a shrub/perennial of overall height `size` (m).  Origin at base centre."""
    if kind in ("oakleaf_hydrangea", "hydrangea_ball", "boxwood", "inkberry", "azalea", "sweetspire"):
        return _shrub_woody(kind, size, seed)
    if kind == "hosta":
        return _shrub_hosta(size, seed)
    if kind == "fern":
        return _shrub_fern(size, seed)
    if kind in ("forest_grass", "switchgrass", "liriope"):
        return _shrub_grass(kind, size, seed)
    raise ValueError(f"unknown shrub kind {kind!r}")


# ----------------------------------------------------------------------------- lawn & ground cover
def _lawn_clump(rng, v):
    mb = MB()
    n = 38
    for i in range(n):
        a = rng.uniform(0, TAU)
        r = 0.04 * math.sqrt(rng.random())
        Lb = rng.uniform(0.05, 0.09) * (1.0 if v != 2 else 0.8)
        lid = rng.random()
        add_blade(mb, Vector((math.cos(r * 0) + 0 if False else r * math.cos(a), r * math.sin(a), 0)), a + rng.gauss(0, 0.6),
                  math.radians(rng.uniform(8, 48)), math.radians(rng.uniform(10, 70)), Lb, rng.uniform(0.003, 0.0048), lid, 3, rng.gauss(0, 0.6))
    return mb, [M_("lawn")]


def _lawn_zoysia(rng, v):
    mb = MB()
    for i in range(90):
        a = rng.uniform(0, TAU)
        r = 0.042 * math.sqrt(rng.random())
        add_blade(mb, Vector((r * math.cos(a), r * math.sin(a), 0)), a + rng.gauss(0, 0.8), math.radians(rng.uniform(6, 38)), math.radians(rng.uniform(10, 55)),
                  rng.uniform(0.032, 0.05), rng.uniform(0.0022, 0.003), rng.random(), 2, rng.gauss(0, 0.6))
    return mb, [M_("lawn_zoysia")]


def _straw_patch(rng, v):
    mb = MB()
    for i in range(24):
        a = rng.uniform(0, TAU)
        c = Vector((rng.gauss(0, 0.09), rng.gauss(0, 0.09), rng.uniform(0.001, 0.012)))
        L = rng.uniform(0.12, 0.2)
        d = Vector((math.cos(a), math.sin(a), 0))
        add_needle(mb, c - d * L * 0.5, (d + Vector((0, 0, rng.gauss(0.05, 0.05)))), L, 0.0022, rng.random(), 0.04)
    return mb, [M_("pine_straw")]


def _litter_patch(rng, v):
    mb = MB()
    for i in range(5):
        a = rng.uniform(0, TAU)
        c = Vector((rng.gauss(0, 0.09), rng.gauss(0, 0.09), 0.004 + 0.006 * i))
        M = _frame(Vector((math.cos(a), math.sin(a), rng.gauss(0.1, 0.15))), Vector((0, 0, 1)))
        add_leaf(mb, c, M, 0.11 * rng.uniform(0.8, 1.2), 0.055, P_lobed(3.5, 0.5, P_ovate(0.7, 0.8), rng.random() * 3), rng.random(), cols=3, rows=12,
                 cup=0.6, fold=0.3, arch=-0.15, ripple=0.06)
    return mb, [M_("leaf_litter")]


def _scatter_gn(target, mask_attribute, coll, density, seed, name, align_normal, scale=(0.8, 1.2), camera=None, cull_distance=0.0, tilt=0.0):
    ng = bpy.data.node_groups.new(f"plant_gn_{name}", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = ng.nodes, ng.links
    gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")
    mask = N.new("GeometryNodeInputNamedAttribute")
    mask.data_type = "FLOAT"
    mask.inputs["Name"].default_value = mask_attribute
    cmp_ = N.new("FunctionNodeCompare")
    cmp_.data_type = "FLOAT"
    cmp_.operation = "GREATER_THAN"
    _en(cmp_, "B").default_value = 0.5
    L.new(mask.outputs["Attribute"], _en(cmp_, "A"))
    cl = N.new("ShaderNodeMath")
    cl.operation = "MULTIPLY"
    cl.inputs[1].default_value = float(density)
    L.new(mask.outputs["Attribute"], cl.inputs[0])
    dens = cl.outputs[0]
    if camera is not None and cull_distance > 0:
        oi = N.new("GeometryNodeObjectInfo")
        oi.inputs["Object"].default_value = camera
        oi.transform_space = "ORIGINAL"
        pos = N.new("GeometryNodeInputPosition")
        dist = N.new("ShaderNodeVectorMath")
        dist.operation = "DISTANCE"
        L.new(pos.outputs[0], dist.inputs[0])
        L.new(oi.outputs["Location"], dist.inputs[1])
        mr = N.new("ShaderNodeMapRange")
        mr.inputs["From Min"].default_value = cull_distance * 0.4
        mr.inputs["From Max"].default_value = cull_distance
        mr.inputs["To Min"].default_value = 1.0
        mr.inputs["To Max"].default_value = 0.2
        mr.clamp = True
        L.new(dist.outputs["Value"], mr.inputs["Value"])
        mm = N.new("ShaderNodeMath")
        mm.operation = "MULTIPLY"
        L.new(dens, mm.inputs[0])
        L.new(mr.outputs["Result"], mm.inputs[1])
        dens = mm.outputs[0]
    ds = N.new("GeometryNodeDistributePointsOnFaces")
    ds.distribute_method = "RANDOM"
    ds.inputs["Seed"].default_value = seed
    L.new(gi.outputs[0], ds.inputs["Mesh"])
    L.new(cmp_.outputs["Result"], ds.inputs["Selection"])
    L.new(dens, _en(ds, "Density"))
    ci = N.new("GeometryNodeCollectionInfo")
    ci.inputs["Collection"].default_value = coll
    ci.inputs["Separate Children"].default_value = True
    ci.inputs["Reset Children"].default_value = True
    io = N.new("GeometryNodeInstanceOnPoints")
    io.inputs["Pick Instance"].default_value = True
    L.new(ds.outputs["Points"], io.inputs["Points"])
    L.new(ci.outputs[0], io.inputs["Instance"])
    ri = N.new("FunctionNodeRandomValue")
    ri.data_type = "INT"
    _en(ri, "Min").default_value = 0
    _en(ri, "Max").default_value = max(len(coll.objects) - 1, 0)
    _en(ri, "Seed").default_value = seed + 7
    L.new(_eno(ri), io.inputs["Instance Index"])
    # rotation
    rz = N.new("FunctionNodeRandomValue")
    rz.data_type = "FLOAT"
    _en(rz, "Min").default_value = 0.0
    _en(rz, "Max").default_value = TAU
    _en(rz, "Seed").default_value = seed + 11
    rv = N.new("FunctionNodeRandomValue")
    rv.data_type = "FLOAT_VECTOR"
    _en(rv, "Min").default_value = (-tilt, -tilt, 0.0)
    _en(rv, "Max").default_value = (tilt, tilt, 0.0)
    _en(rv, "Seed").default_value = seed + 13
    cz = N.new("ShaderNodeCombineXYZ")
    L.new(_eno(rz), cz.inputs["Z"])
    vadd = N.new("ShaderNodeVectorMath")
    vadd.operation = "ADD"
    L.new(cz.outputs[0], vadd.inputs[0])
    L.new(_eno(rv, "Value"), vadd.inputs[1])
    e2r = N.new("FunctionNodeEulerToRotation")
    L.new(vadd.outputs[0], e2r.inputs["Euler"])
    rot = e2r.outputs[0]
    if align_normal:
        rr = N.new("FunctionNodeRotateRotation")
        L.new(ds.outputs["Rotation"], rr.inputs[0])
        L.new(e2r.outputs[0], rr.inputs[1])
        rot = rr.outputs[0]
    L.new(rot, io.inputs["Rotation"])
    rs = N.new("FunctionNodeRandomValue")
    rs.data_type = "FLOAT"
    _en(rs, "Min").default_value = scale[0]
    _en(rs, "Max").default_value = scale[1]
    _en(rs, "Seed").default_value = seed + 17
    L.new(_eno(rs), io.inputs["Scale"])
    jn = N.new("GeometryNodeJoinGeometry")
    L.new(gi.outputs[0], jn.inputs[0])
    L.new(io.outputs[0], jn.inputs[0])
    L.new(jn.outputs[0], go.inputs[0])
    md = target.modifiers.new(name, "NODES")
    md.node_group = ng
    return md


def add_lawn(target, mask_attribute: str = "lawn", density: float = 400.0, seed: int = 0, camera=None, cull_distance: float = 0.0, grass_type: str = "zoysia"):
    """Scatter grass clumps on faces where `mask_attribute` > 0.5; density = clumps/m2.
    grass_type 'zoysia' (fine 2-3 mm blades, ~4-5 cm mowed carpet) or 'fescue' (5 mm blades, 5-9 cm)."""
    if grass_type == "zoysia":
        coll = _proto("lawn_zoysia", _lawn_zoysia, 3)
    elif grass_type == "fescue":
        coll = _proto("lawn_clump", _lawn_clump, 3)
    else:
        raise ValueError(grass_type)
    return _scatter_gn(target, mask_attribute, coll, density, seed, "plant_lawn", False, (0.8, 1.25), camera, cull_distance, tilt=0.12)


def add_groundcover(target, mask_attribute: str, kind: str, density: float, seed: int = 0):
    """kind 'pine_straw' or 'leaf_litter': flat scattered patches (density = patches/m2)."""
    if kind == "pine_straw":
        coll = _proto("pine_straw", _straw_patch, 3)
    elif kind == "leaf_litter":
        coll = _proto("leaf_litter", _litter_patch, 3)
    else:
        raise ValueError(kind)
    return _scatter_gn(target, mask_attribute, coll, density, seed, f"plant_{kind}", True, (0.85, 1.2))


# ----------------------------------------------------------------------------- selftest
def _sky_world(sun_elev=48, sun_rot=215):
    w = bpy.data.worlds.get("plant_test_world") or bpy.data.worlds.new("plant_test_world")
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    sky = nt.nodes.new("ShaderNodeTexSky")
    sky.sky_type = "MULTIPLE_SCATTERING"
    sky.sun_elevation = math.radians(sun_elev)
    sky.sun_rotation = math.radians(sun_rot)
    sky.sun_size = math.radians(0.6)
    bg = nt.nodes.new("ShaderNodeBackground")
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(sky.outputs[0], bg.inputs[0])
    nt.links.new(bg.outputs[0], out.inputs[0])
    bpy.context.scene.world = w


def _render(path, cam_loc, target, lens, res=(960, 540), samples=64):
    if os.environ.get("PLANT_FAST"):
        res, samples = (720, 405), 24
    sc = bpy.context.scene
    cam = bpy.data.objects.get("plant_test_cam")
    if cam is None:
        cam = bpy.data.objects.new("plant_test_cam", bpy.data.cameras.new("plant_test_cam"))
        sc.collection.objects.link(cam)
    cam.location = cam_loc
    cam.data.lens = lens
    cam.data.clip_end = 400
    d = Vector(target) - Vector(cam_loc)
    cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    sc.camera = cam
    sc.render.engine = "CYCLES"
    cy = sc.cycles
    cy.device = "CPU"
    cy.samples = samples
    cy.use_denoising = True
    cy.max_bounces = 6
    cy.diffuse_bounces = 4
    cy.transmission_bounces = 4
    cy.transparent_max_bounces = 4
    cy.use_adaptive_sampling = True
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.resolution_percentage = 100
    sc.render.filepath = path
    sc.render.image_settings.file_format = "PNG"
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.exposure = float(os.environ.get("PLANT_EXPO", "-3.6"))
    bpy.ops.render.render(write_still=True)


def _ground(size, mask_val=1.0, name="plant_test_ground"):
    me = bpy.data.meshes.new(name)
    n = 40
    vs = [((i / n - 0.5) * size, (j / n - 0.5) * size, 0.0) for j in range(n + 1) for i in range(n + 1)]
    fs = [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i) for j in range(n) for i in range(n)]
    me.from_pydata(vs, [], fs)
    a = me.attributes.new("lawn", "FLOAT", "POINT")
    a.data.foreach_set("value", [mask_val] * len(vs))
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    pb = m.node_tree.nodes["Principled BSDF"]
    pb.inputs["Base Color"].default_value = (0.03, 0.04, 0.015, 1)
    pb.inputs["Roughness"].default_value = 1.0
    pb.inputs["Specular IOR Level"].default_value = 0.0
    me.materials.append(m)
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    return ob


def _selftest():
    import time
    here = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(here, "previews")
    os.makedirs(out, exist_ok=True)
    which = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else ["trees", "shrubs", "lawn"]
    sc = bpy.context.scene
    for ob in list(sc.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    _sky_world()

    if "trees" in which:
        t0 = time.time()
        g = _ground(300)
        add_lawn(g, "lawn", 25.0, 1)  # sparse ground texture only (far view)
        specs = [("oak", 20, -24, 5), ("pine", 24, -3, 10), ("maple", 9, 10, -8), ("river_birch", 8, 21, -16), ("japanese_maple", 3, 2, -34), ("dogwood", 5, -9, -30)]
        for k, h, x, y in specs:
            o = make_tree(k, h, 3)
            o.location = (x, y, 0)
        print("trees built", round(time.time() - t0, 1))
        _render(os.path.join(out, "plants_trees.png"), (0, -64, 6), (0, 0, 7), 28)
        print("trees render", round(time.time() - t0, 1))
        for k, h, x, y in specs:
            bpy.data.objects.remove(bpy.data.objects[f"tree_{k}_3"], do_unlink=True)
        bpy.data.objects.remove(g, do_unlink=True)
    if "trees2" in which:
        g = _ground(300)
        add_lawn(g, "lawn", 25.0, 1)
        sp2 = [("cryptomeria", 10, -12, 3), ("magnolia", 6, -2, -4), ("holly", 6, 6, -4), ("redbud", 6, 13, -5)]
        for k, h, x, y in sp2:
            make_tree(k, h, 2).location = (x, y, 0)
        _render(os.path.join(out, "plants_trees2.png"), (0, -34, 3.5), (0, 0, 4.5), 30)
    for w in which:
        if w.startswith("one:"):
            pr = w.split(":")
            k, h = pr[1], float(pr[2])
            zf, df = (float(pr[3]), float(pr[4])) if len(pr) > 4 else (0.45, 2.2)
            for ob in list(sc.objects):
                if ob.name != "plant_test_cam":
                    bpy.data.objects.remove(ob, do_unlink=True)
            g = _ground(300)
            if k in ("oak", "pine", "maple", "river_birch", "japanese_maple", "dogwood"):
                o = make_tree(k, h, 3)
            else:
                o = make_shrub(k, h, 3)
            dist = max(h * df, 2.0)
            _render(os.path.join(out, f"plants_one_{k}.png"), (dist * 0.3, -dist, h * zf), (0, 0, h * zf), 35)
    if "oak" in which:
        g = _ground(300)
        o = make_tree("oak", 20, 3)
        _render(os.path.join(out, "plants_oak_close.png"), (-14, -34, 6), (0, 0, 9), 35)
    if "shrubs" in which:
        t0 = time.time()
        g = _ground(60)
        add_lawn(g, "lawn", 150.0, 2)
        kinds = [("oakleaf_hydrangea", 1.5), ("hydrangea_ball", 1.3), ("boxwood", 0.9), ("inkberry", 1.5), ("azalea", 1.1), ("sweetspire", 1.2),
                 ("hosta", 0.4), ("fern", 0.65), ("forest_grass", 0.4), ("switchgrass", 1.3), ("liriope", 0.3)]
        for i, (k, s) in enumerate(kinds):
            o = make_shrub(k, s, 1)
            o.location = ((i - 2.5) * 2.0, 0, 0) if i < 6 else (((i - 6) - 2) * 1.7, -3.6, 0)
        print("shrubs built", round(time.time() - t0, 1))
        _render(os.path.join(out, "plants_shrubs.png"), (0, -11.5, 2.0), (0, 0, 0.6), 30)
        print("shrubs render", round(time.time() - t0, 1))
    if "lawn" in which:
        t0 = time.time()
        for ob in list(sc.objects):
            if ob.name != "plant_test_cam":
                bpy.data.objects.remove(ob, do_unlink=True)
        g = _ground(60)
        for nm, fn in (("straw", lambda c: c.y > 2.0), ("lawn_f", lambda c: c.y <= 2.0 and c.x >= 0.0), ("lawn", lambda c: c.y <= 2.0 and c.x < 0.0)):
            at = g.data.attributes["lawn"] if nm == "lawn" else g.data.attributes.new(nm, "FLOAT", "POINT")
            at.data.foreach_set("value", [1.0 if fn(v.co) else 0.0 for v in g.data.vertices])
        add_lawn(g, "lawn", 400.0, 3, grass_type="zoysia")
        add_lawn(g, "lawn_f", 400.0, 5, grass_type="fescue")
        add_groundcover(g, "straw", "pine_straw", 40.0, 4)
        _render(os.path.join(out, "plants_lawn.png"), (0.0, -2.2, 0.9), (0, 0.5, 0.0), 35)
        print("lawn render", round(time.time() - t0, 1))
    import resource
    print("peak RSS MB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024)


if __name__ == "__main__":
    _selftest()
