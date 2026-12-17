"""Site geometry: terrain with drainage grading, fences, house, porch, deck, hardscape.

Coordinates (meters, Z up):
  x = 0 at the green-house-side fence, +x along the house toward the deck side.
  y = 0 at the rear basement wall of the house, +y toward the back fence.
  z = 0 at the patio slab.
All dimensions come from site_dims.json (feet). Edit that file, then re-run build.py.
"""
import json
import math
import os
import random

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
FT = 0.3048


# ----------------------------------------------------------------------------- dims
def load_dims(path=os.path.join(HERE, "site_dims.json")):
    with open(path) as f:
        d = json.load(f)
    m = {k[:-3]: v * FT for k, v in d.items() if k.endswith("_ft")}
    return m


DIM = load_dims()
W = DIM["yard_width"]          # green fence (x=0) to deck-side fence
D = DIM["yard_depth"]          # house wall (y=0) to back fence
HX0 = DIM["house_green_corner_x"]
HX1 = HX0 + DIM["house_width"]
PX0 = DIM["porch_x0"] - 0.6     # porch is 0.6 m inside the house corner in the photos
PX1 = PX0 + DIM["porch_width"]
PY1 = DIM["porch_depth"] * 0.88  # screened part; stairs pass in front of it
FLOOR = DIM["main_floor_height"]


# ----------------------------------------------------------------------------- materials
def mat(name, color=(0.5, 0.5, 0.5), rough=0.8):
    """Use materials.get(name) when that module provides it; else a plain stand-in."""
    m = bpy.data.materials.get(name)
    if m:
        return m
    try:
        import materials  # noqa: WPS433
        if name in getattr(materials, "NAMES", []):
            return materials.get(name)
    except Exception as e:  # module missing or broken: keep building
        print("materials fallback for", name, e)
    m = bpy.data.materials.new(name)
    m.diffuse_color = (*color, 1)
    bsdf = m.node_tree.nodes.get("Principled BSDF") if m.node_tree else None
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (*color, 1)
        bsdf.inputs["Roughness"].default_value = rough
    return m


def own_mat(name, color, rough=0.8, metallic=0.0):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metallic
    return m


# ----------------------------------------------------------------------------- curves & masks
def catmull(points, closed=False, n=10):
    p = [np.array(q, float) for q in points]
    if closed:
        p = [p[-1]] + p + [p[0], p[1]]
    else:
        p = [2 * p[0] - p[1]] + p + [2 * p[-1] - p[-2]]
    out = []
    for i in range(1, len(p) - 2):
        p0, p1, p2, p3 = p[i - 1], p[i], p[i + 1], p[i + 2]
        for t in np.linspace(0, 1, n, endpoint=False):
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    if not closed:
        out.append(p[-2])
    return np.array(out)


def inside(px, py, poly):
    res = np.zeros(px.shape, bool)
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        cond = (y1 > py) != (y2 > py)
        xi = (x2 - x1) * (py - y1) / ((y2 - y1) + 1e-12) + x1
        res ^= cond & (px < xi)
    return res


def dist_polyline(px, py, line):
    """Distance to polyline and arc-length parameter (0..1) of the closest point."""
    best = np.full(px.shape, 1e9)
    para = np.zeros(px.shape)
    seg = np.linalg.norm(np.diff(line, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    for i in range(len(line) - 1):
        a, b = line[i], line[i + 1]
        ab = b - a
        t = np.clip(((px - a[0]) * ab[0] + (py - a[1]) * ab[1]) / (ab @ ab + 1e-12), 0, 1)
        d = np.hypot(px - (a[0] + t * ab[0]), py - (a[1] + t * ab[1]))
        m = d < best
        best = np.where(m, d, best)
        para = np.where(m, (cum[i] + t * seg[i]) / cum[-1], para)
    return best, para


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# ----------------------------------------------------------------------------- design layout
# Dry creek: starts at the high deck-side back corner, follows the back fence,
# turns down the green-side fence into a rain garden, overflows toward gate B.
CREEK = catmull([
    (W - 1.4, D - 2.4), (W - 4.5, D - 2.2), (W * 0.70, D - 2.9), (W * 0.55, D - 2.4),
    (W * 0.41, D - 2.9), (W * 0.27, D - 2.5), (W * 0.15, D - 3.1), (3.4, D - 4.8),
    (3.0, D - 7.4), (3.9, 10.0),
], n=14)
RAIN = (4.2, 8.0, 1.75)                       # rain garden center x, y, radius
RAIN_STONE = 0.9                              # cobble spillway radius inside the planted basin
OUTLET = catmull([(3.6, 6.4), (2.4, 4.6), (1.7, 2.6), (1.5, 0.9)], n=10)
FIRE = (W - 5.0, D * 0.655, 2.25)             # fire pit patio center x, y, radius
LAWN = catmull([
    (6.6, 7.0), (8.5, 6.9), (11.6, 6.3), (14.3, 6.2), (17.3, 6.3), (19.4, 7.4), (18.2, 9.0),
    (16.4, 10.3), (17.6, 11.9), (19.6, 12.6), (16.6, D - 4.3), (12.0, D - 4.25), (8.5, D - 4.3), (6.6, D - 5.0), (6.1, 11.8),
    (6.5, 9.4),
], closed=True, n=12)
PATIO = catmull([
    (HX0 + 0.1, 0.0), (PX1 + 0.15, 0.0), (PX1 + 0.15, PY1 + 0.1), (PX0 + 1.9, PY1 + 0.1), (PX0 + 1.6, 5.9),
    (PX0 - 0.6, 6.3), (PX0 - 3.6, 6.2), (HX0 + 3.2, 5.8), (HX0 + 0.5, 4.4), (HX0 + 0.1, 2.0),
], closed=True, n=10)
STEPS = catmull([(PX0 + 0.4, 5.15), (PX0 + 3.0, 6.0), (17.8, 7.4), (20.0, 9.6), (FIRE[0] - FIRE[2] - 0.2, FIRE[1] - 0.6)], n=8)
GATE_A_PATH = catmull([(W - 4.0, 1.4), (W - 2.7, 4.5), (W - 2.4, 8.0), (FIRE[0] + 0.7, FIRE[1] - FIRE[2])], n=8)
BENCH = (W * 0.36, D - 0.9)                   # teak bench nook across the creek


def ground_z(x, y):
    """Finished grade before creek carving (meters). Works on numpy arrays."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    t = np.clip(y / D, 0, 1.2)
    rise_back = DIM["back_fence_rise_green_corner"] + (DIM["back_fence_rise_deck_corner"] - DIM["back_fence_rise_green_corner"]) * np.clip(x / W, 0, 1.2) ** 1.6
    z = -0.08 + (rise_back + 0.08) * smoothstep(0.28, 1.0, t) ** 1.2
    z += 0.55 * smoothstep(0.62, 1.0, x / W) * smoothstep(0.15, 0.9, t)
    # regrade: lawn tilts 1.5 % toward the green side so sheet flow reaches the rain garden
    z += 0.22 * np.clip(x / W, 0, 1) * (1 - smoothstep(0.55, 1.0, t))
    # fire pit pad: level terrace
    d = np.hypot(x - FIRE[0], y - FIRE[1])
    pad = float(_fire_level())
    w = 1 - smoothstep(FIRE[2] + 0.2, FIRE[2] + 1.6, d)
    return z * (1 - w) + pad * w


def _fire_level():
    x, y = FIRE[0], FIRE[1]
    t = y / D
    rise_back = DIM["back_fence_rise_green_corner"] + (DIM["back_fence_rise_deck_corner"] - DIM["back_fence_rise_green_corner"]) * (x / W) ** 1.6
    z = -0.08 + (rise_back + 0.08) * float(smoothstep(0.28, 1.0, t)) ** 1.2
    z += 0.55 * float(smoothstep(0.62, 1.0, x / W) * smoothstep(0.15, 0.9, t)) + 0.22 * (x / W) * (1 - float(smoothstep(0.55, 1.0, t)))
    return z


def _fbm(x, y, seed=1):
    rng = np.random.default_rng(seed)
    z = np.zeros_like(x)
    amp, f = 1.0, 0.35
    for _ in range(5):
        a, ph1, ph2 = rng.uniform(0, math.pi * 2, 3)
        u = x * math.cos(a) + y * math.sin(a)
        v = -x * math.sin(a) + y * math.cos(a)
        z += amp * np.sin(u * f + ph1) * np.sin(v * f * 1.3 + ph2)
        amp *= 0.5
        f *= 2.1
    return z


def zones(px, py):
    """Masks and carved elevation for arbitrary points."""
    z = ground_z(px, py)
    dc, sc = dist_polyline(px, py, CREEK)
    hw = 0.55 + 0.25 * np.sin(sc * 23.0) ** 2 + 0.15 * sc       # creek half-width varies 0.55-0.95 m
    creek = dc < hw
    carve = 0.26 * np.clip(1 - (dc / hw) ** 2, 0, 1) ** 0.7
    do, _ = dist_polyline(px, py, OUTLET)
    outlet = do < 0.38
    carve = np.maximum(carve, 0.14 * np.clip(1 - (do / 0.38) ** 2, 0, 1) ** 0.7)
    dr = np.hypot(px - RAIN[0], py - RAIN[1])
    rain = dr < RAIN[2]
    carve = np.maximum(carve, 0.38 * np.clip(1 - (dr / RAIN[2]) ** 2, 0, 1) ** 0.5)
    z = z - carve + 0.012 * _fbm(px, py)
    lawn = inside(px, py, LAWN) & ~creek & ~rain
    patio = inside(px, py, PATIO) | ((px > PX0 - 0.05) & (px < PX1 + 0.05) & (py < PY1 + 0.05) & (px < HX1))
    fire = np.hypot(px - FIRE[0], py - FIRE[1]) < FIRE[2]
    z = np.where(patio, np.minimum(z, -0.06), z)
    z = np.where(fire, np.minimum(z, _fire_level() - 0.05), z)
    water = creek | (dr < RAIN_STONE) | outlet   # planted basin ring around a cobble spillway
    bed = ~lawn & ~water & ~patio & ~fire
    return dict(z=z, creek=water.astype(float), rain=rain.astype(float), lawn=(lawn & ~patio).astype(float),
                bed=bed.astype(float), patio=patio, fire=fire, creek_param=sc, creek_dist=dc, creek_hw=hw)


# ----------------------------------------------------------------------------- mesh helpers
def new_obj(name, mesh, coll=None):
    o = bpy.data.objects.new(name, mesh)
    (coll or bpy.context.scene.collection).objects.link(o)
    return o


def box(bm, x0, y0, z0, x1, y1, z1, mi=0, mat_world=None):
    r = bmesh.ops.create_cube(bm, size=1.0)
    vs = r["verts"]
    s = Matrix.Diagonal(((x1 - x0), (y1 - y0), (z1 - z0), 1))
    t = Matrix.Translation(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))
    M = (mat_world or Matrix.Identity(4)) @ t @ s
    bmesh.ops.transform(bm, matrix=M, verts=vs)
    for f in {f for v in vs for f in v.link_faces}:
        f.material_index = mi
    return vs


def beam(bm, p0, p1, w, h, mi=0, up=Vector((0, 0, 1))):
    """Box of cross-section w x h from p0 to p1."""
    p0, p1 = Vector(p0), Vector(p1)
    d = p1 - p0
    L = d.length
    xa = d.normalized()
    ya = up.cross(xa)
    if ya.length < 1e-6:
        ya = Vector((0, 1, 0)).cross(xa)
    ya.normalize()
    za = xa.cross(ya)
    R = Matrix((xa, ya, za)).transposed().to_4x4()
    M = Matrix.Translation(p0) @ R
    return box(bm, 0, -w / 2, -h / 2, L, w / 2, h / 2, mi, M)


def finish(bm, name, mats, coll=None, bevel=0.0, smooth=False):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for m in mats:
        me.materials.append(m)
    o = new_obj(name, me, coll)
    if bevel:
        mod = o.modifiers.new("bevel", "BEVEL")
        mod.width = bevel
        mod.segments = 1
        mod.limit_method = "ANGLE"
        mod.harden_normals = False
    return o


# ----------------------------------------------------------------------------- terrain
def _resample(line, step=0.06, closed=False):
    pts = np.asarray(line, float)
    if closed:
        pts = np.vstack([pts, pts[:1]])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    n = max(int(cum[-1] / step), 3)
    s = np.linspace(0, cum[-1], n, endpoint=not closed)
    return np.stack([np.interp(s, cum, pts[:, 0]), np.interp(s, cum, pts[:, 1])], -1)


def _offset(line, hw_fn):
    d = np.gradient(line, axis=0)
    d /= np.linalg.norm(d, axis=1)[:, None] + 1e-12
    n = np.stack([-d[:, 1], d[:, 0]], -1)
    t = np.linspace(0, 1, len(line))
    hw = hw_fn(t)[:, None]
    return line + n * hw, line - n * hw


def zone_boundaries():
    """Closed and open polylines that faces must not straddle."""
    out = [(_resample(LAWN, closed=True), True), (_resample(PATIO, closed=True), True),
           (_resample(circle(*FIRE), closed=True), True), (_resample(circle(*RAIN), closed=True), True),
           (_resample(circle(RAIN[0], RAIN[1], RAIN_STONE), closed=True), True)]
    cr = _resample(CREEK, 0.05)
    _, sc = dist_polyline(cr[:, 0], cr[:, 1], CREEK)
    hw = lambda t: 0.55 + 0.25 * np.sin(np.interp(t, np.linspace(0, 1, len(sc)), sc) * 23.0) ** 2 + 0.15 * t  # noqa: E731
    for side in _offset(cr, hw):
        out.append((side, False))
    ol = _resample(OUTLET, 0.05)
    for side in _offset(ol, lambda t: np.full_like(t, 0.38)):
        out.append((side, False))
    return out


def build_terrain(coll, res=0.1):
    """Constrained Delaunay terrain: every zone edge follows its designed curve exactly."""
    from mathutils import geometry as G
    xs = np.arange(-0.2, W + 0.2 + 1e-6, res)
    ys = np.arange(-0.3, D + 0.2 + 1e-6, res)
    gx, gy = np.meshgrid(xs, ys)
    jit = np.random.default_rng(3).uniform(-0.25, 0.25, (2,) + gx.shape) * res
    grid = np.stack([gx + jit[0], gy + jit[1]], -1).reshape(-1, 2)
    grid[:, 0] = np.clip(grid[:, 0], -0.2, W + 0.2)
    grid[:, 1] = np.clip(grid[:, 1], -0.3, D + 0.2)
    cons, edges = [], []
    for line, closed in zone_boundaries():
        line = line[(line[:, 0] > -0.15) & (line[:, 0] < W + 0.15) & (line[:, 1] > -0.25) & (line[:, 1] < D + 0.15)]
        if len(line) < 2:
            continue
        base = len(cons)
        cons.extend(map(tuple, line))
        n = len(line)
        edges += [(base + i, base + i + 1) for i in range(n - 1)]
        if closed:
            edges.append((base + n - 1, base))
    cons = np.array(cons)
    # drop grid points that crowd a constraint vertex
    from mathutils import kdtree
    kd = kdtree.KDTree(len(cons))
    for i, p in enumerate(cons):
        kd.insert((p[0], p[1], 0), i)
    kd.balance()
    keep = np.array([kd.find((p[0], p[1], 0))[2] > 0.045 for p in grid])
    grid = grid[keep]
    pts = np.vstack([cons, grid])
    verts, _, faces, *_ = G.delaunay_2d_cdt([tuple(p) for p in pts], edges, [], 0, 1e-6, False)
    vx = np.array([v[0] for v in verts])
    vy = np.array([v[1] for v in verts])
    Z = zones(vx, vy)
    me = bpy.data.meshes.new("terrain")
    me.from_pydata([(x, y, z) for x, y, z in zip(vx, vy, Z["z"])], [], [tuple(f) for f in faces])
    fi = [np.array(f) for f in faces]
    cx = np.array([vx[f].mean() for f in fi])
    cy = np.array([vy[f].mean() for f in fi])
    F = zones(cx, cy)
    mi = np.full(cx.shape, 2)
    mi = np.where(F["lawn"] > 0.5, 0, mi)
    mi = np.where(F["creek"] > 0.5, 1, mi)
    mi = np.where(F["patio"] | F["fire"], 4, mi)
    me.polygons.foreach_set("material_index", mi.astype(np.int32))
    for key in ("lawn", "creek", "bed", "rain"):
        a = me.attributes.new(key, "FLOAT", "FACE")
        v = F[key].astype(np.float32)
        if key == "bed":
            v = (mi == 2).astype(np.float32)
        a.data.foreach_set("value", v)
    pine = (Z["bed"] > 0.5) & ((vx > W * 0.64) | (vy > D - 2.8) | (vx < 2.2))
    a = me.attributes.new("pine_straw", "FLOAT", "POINT")
    a.data.foreach_set("value", pine.astype(np.float32))
    me.update(calc_edges=True)
    for m in (mat("soil_lawn", (0.16, 0.12, 0.07)), mat("gravel_pea", (0.45, 0.42, 0.38)),
              mat("mulch_pine_bark", (0.10, 0.06, 0.035)), mat("pine_straw", (0.33, 0.17, 0.07)),
              mat("gravel_pea", (0.45, 0.42, 0.38))):
        me.materials.append(m)
    me.shade_smooth()
    print(f"[yard] terrain {len(vx)} verts {len(faces)} faces")
    return new_obj("terrain", me, coll)


def build_surround(coll):
    """Neighbor lots and the wooded slope behind the back fence."""
    xs = np.arange(-45, W + 45, 1.0)
    ys = np.arange(-25, D + 60, 1.0)
    gx, gy = np.meshgrid(xs, ys)
    cx = np.clip(gx, 0, W)
    cy = np.clip(gy, 0, D)
    z = ground_z(cx, cy)
    behind = np.clip(gy - D, 0, None)
    z = z + 0.05 * behind + 0.25 * _fbm(gx * 0.5, gy * 0.5, 7) * smoothstep(0, 6, behind)
    side = np.clip(gx - W, 0, None)
    z = z + 0.05 * side
    inyard = (gx > 0.3) & (gx < W - 0.3) & (gy > 0.3) & (gy < D - 0.3)
    z = np.where(inyard, z - 0.6, z)
    z = np.where(gy < 0, np.minimum(z, -0.05), z)
    nx, ny = len(xs), len(ys)
    co = np.stack([gx, gy, z - 0.02], -1).reshape(-1, 3)
    me = bpy.data.meshes.new("surround")
    me.vertices.add(len(co))
    me.vertices.foreach_set("co", co.ravel())
    i = np.arange(nx - 1)[None, :] + (np.arange(ny - 1) * nx)[:, None]
    quads = np.stack([i, i + 1, i + nx + 1, i + nx], -1).reshape(-1, 4)
    me.loops.add(quads.size)
    me.loops.foreach_set("vertex_index", quads.ravel())
    me.polygons.add(len(quads))
    me.polygons.foreach_set("loop_start", np.arange(0, quads.size, 4))
    me.polygons.foreach_set("loop_total", np.full(len(quads), 4))
    fcx = (gx[:-1, :-1] + gx[1:, 1:]) / 2
    fcy = (gy[:-1, :-1] + gy[1:, 1:]) / 2
    woods = (fcy > D + 0.5) | (fcx > W + 0.5)
    me.polygons.foreach_set("material_index", woods.ravel().astype(np.int32))
    me.update(calc_edges=True)
    lawnmask = (~((gy > D + 0.5) | (gx > W + 0.5))) & (gx < -0.3)
    a = me.attributes.new("neighbor_lawn", "FLOAT", "POINT")
    a.data.foreach_set("value", lawnmask.ravel().astype(np.float32))
    a = me.attributes.new("leaf_litter", "FLOAT", "POINT")
    a.data.foreach_set("value", ((gy > D + 0.5) | (gx > W + 0.5)).ravel().astype(np.float32))
    me.materials.append(mat("soil_lawn", (0.16, 0.12, 0.07)))
    me.materials.append(mat("mulch_pine_bark", (0.10, 0.06, 0.035)))   # dark forest floor
    me.shade_smooth()
    return new_obj("surround", me, coll)


# ----------------------------------------------------------------------------- fences
def fence_run(bm, p0, p1, board_h, gaps, topper, panel=None, mw=0, ms=1):
    """Stepped wood privacy fence with a black picket topper. Board face toward the yard."""
    panel = panel or DIM["fence_panel"]
    p0, p1 = np.array(p0, float), np.array(p1, float)
    L = np.linalg.norm(p1 - p0)
    u = (p1 - p0) / L
    n = int(math.ceil(L / panel))
    ang = math.atan2(u[1], u[0])
    R = Matrix.Rotation(ang, 4, "Z")
    bw = 0.14
    for k in range(n):
        a, b = k * L / n, (k + 1) * L / n
        mid = p0 + u * (a + b) / 2
        g = float(max(ground_z(*(p0 + u * a)), ground_z(*(p0 + u * b)), ground_z(*mid)))
        top = g + board_h
        for s in (a,):
            P = p0 + u * s
            gp = float(ground_z(*P))
            box(bm, -0.045, -0.045, gp - 0.05, 0.045, 0.045, top + topper + 0.04, mw, Matrix.Translation((*P, 0)) @ R)
        # rails on the back side
        T = Matrix.Translation((*(p0 + u * a), 0)) @ R
        for rz in (0.25, board_h * 0.5, board_h - 0.15):
            box(bm, 0.0, 0.03, top - board_h + rz, b - a, 0.07, top - board_h + rz + 0.09, mw, T)
        s = a + 0.05
        while s < b - 0.05:
            P = p0 + u * (s + bw / 2)
            gb = float(ground_z(*P)) - 0.03
            box(bm, s - a, -0.008, gb, s - a + bw, 0.008, top, mw, T)
            s += bw + gaps
        # cap rail, topper pickets, top rail
        box(bm, 0.0, -0.03, top, b - a, 0.05, top + 0.035, mw, T)
        box(bm, 0.0, -0.02, top + topper, b - a, 0.04, top + topper + 0.035, mw, T)
        s = a + 0.09
        while s < b - 0.05:
            box(bm, s - a - 0.011, 0.0, top + 0.035, s - a + 0.011, 0.02, top + topper, ms, T)
            s += 0.105
    P = p1
    gp = float(ground_z(*P))
    g = float(ground_z(*(p1 - u * 0.5)))
    box(bm, -0.045, -0.045, gp - 0.05, 0.045, 0.045, g + board_h + topper + 0.04, mw, Matrix.Translation((*P, 0)) @ R)


def build_fences(coll):
    bm = bmesh.new()
    top = DIM["fence_topper"]
    # run direction sets the board face: rails end up on the local +y side (outside the yard)
    fence_run(bm, (0, D), (W, D), DIM["fence_height_back"], 0.004, top)            # back
    fence_run(bm, (0, 0.4), (0, D), DIM["fence_height_side"], 0.035, top)          # green side, spaced boards
    fence_run(bm, (W, D), (W, 1.4), DIM["fence_height_back"], 0.004, top)          # deck side
    fence_run(bm, (HX0 - 0.05, 0.4), (0, 0.4), DIM["fence_height_back"], 0.02, top, panel=1.9)   # gate B run
    fence_run(bm, (W, 1.4), (HX1 + 0.6, 1.4), DIM["fence_height_back"], 0.02, top, panel=2.0)    # gate A run
    # runs along x take the y-seam variant so texture seams never cross the modeled boards
    for f in bm.faces:
        if f.material_index == 0 and abs(f.normal.x) > 0.7:
            f.material_index = 2
    return finish(bm, "fences", [mat("fence_charcoal_y", (0.05, 0.05, 0.05)), mat("steel_black", (0.03, 0.03, 0.03), 0.4),
                                 mat("fence_charcoal", (0.05, 0.05, 0.05))], coll, bevel=0.004)


# ----------------------------------------------------------------------------- house
def window(bm, x, z, w, h, yface, mi_glass=2, mi_trim=1, mull=True):
    box(bm, x - w / 2, yface - 0.02, z, x + w / 2, yface + 0.012, z + h, mi_glass)
    t = 0.09
    box(bm, x - w / 2 - t, yface, z - t, x + w / 2 + t, yface + 0.04, z, mi_trim)
    box(bm, x - w / 2 - t, yface, z + h, x + w / 2 + t, yface + 0.04, z + h + t, mi_trim)
    box(bm, x - w / 2 - t, yface, z, x - w / 2, yface + 0.04, z + h, mi_trim)
    box(bm, x + w / 2, yface, z, x + w / 2 + t, yface + 0.04, z + h, mi_trim)
    box(bm, x - w / 2 - t - 0.02, yface, z - t - 0.03, x + w / 2 + t + 0.02, yface + 0.06, z - t, mi_trim)  # sill
    if mull:
        box(bm, x - w / 2, yface, z + h / 2 - 0.025, x + w / 2, yface + 0.025, z + h / 2 + 0.025, mi_trim)
        for k in (1, 2):
            box(bm, x - w / 2 + w * k / 3 - 0.008, yface, z, x - w / 2 + w * k / 3 + 0.008, yface + 0.02, z + h, mi_trim)


def hip_roof(bm, x0, y0, x1, y1, z, pitch, mi, over=0.45):
    x0, y0, x1, y1 = x0 - over, y0 - over, x1 + over, y1 + over
    hd = (y1 - y0) / 2
    rise = hd * pitch
    yc = (y0 + y1) / 2
    r0, r1 = x0 + hd, x1 - hd
    v = [bm.verts.new(p) for p in ((x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z), (r0, yc, z + rise), (r1, yc, z + rise))]
    for f in ((v[0], v[1], v[5], v[4]), (v[2], v[3], v[4], v[5]), (v[1], v[2], v[5]), (v[3], v[0], v[4])):
        bm.faces.new(f).material_index = mi
    for a, b in ((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0)):
        beam(bm, (a[0], a[1], z - 0.1), (b[0], b[1], z - 0.1), 0.06, 0.22, 1)   # fascia + gutter line
    return z + rise


def build_house(coll):
    bm = bmesh.new()
    H = FLOOR * 3 + 0.1
    yb = -11.5
    box(bm, HX0, yb, -0.3, HX1, 0, H, 0)                        # main block
    # basement level (z 0..FLOOR)
    window(bm, HX0 + 1.9, 0.0, 1.55, 2.1, 0.0, mull=False)       # french doors
    box(bm, HX0 + 1.9 - 0.012, 0.01, 0.0, HX0 + 1.9 + 0.012, 0.05, 2.1, 1)
    for x in (HX0 + 4.6, HX0 + 5.7, PX0 + 1.4, PX0 + 4.2):
        window(bm, x, 0.85, 0.85, 1.35, 0.0)
    window(bm, PX0 + 2.8, 0.0, 0.95, 2.1, 0.0, mull=False)       # door under porch
    # bay: two-story bump-out
    bx0, bx1 = HX0 + 7.0, HX0 + 9.4
    box(bm, bx0, 0, FLOOR, bx1, 0.75, H, 0)
    for zf in (FLOOR + 0.9, FLOOR * 2 + 0.7):
        for x in (bx0 + 0.6, bx1 - 0.6):
            window(bm, x, zf, 0.8, 1.65, 0.75)
    hip_roof(bm, bx0, 0, bx1, 0.75, H, 0.5, 3, over=0.25)
    # main + upper floors
    for x in (HX0 + 1.4, HX0 + 2.6, HX0 + 4.6, HX0 + 5.7, HX0 + 11.0, HX0 + 12.2):
        window(bm, x, FLOOR + 0.9, 0.85, 1.6, 0.0)
    for x in (HX0 + 1.4, HX0 + 2.6, HX0 + 4.6, HX0 + 5.7, HX0 + 11.0, HX0 + 12.2, PX0 + 1.5, PX0 + 3.0, PX0 + 4.5):
        window(bm, x, FLOOR * 2 + 0.7, 0.85, 1.5, 0.0)
    # corner boards
    for x in (HX0, HX1 - 0.1):
        box(bm, x - 0.02, -0.12, -0.3, x + 0.12, 0.03, H, 1)
    # band boards between floors
    box(bm, HX0, 0.0, FLOOR - 0.05, HX1, 0.045, FLOOR + 0.15, 1)
    ridge = hip_roof(bm, HX0, yb, HX1, 0, H, 0.75, 3)
    # second hip volume toward the deck side (taller roof massing seen in photos)
    hip_roof(bm, HX0 + 8.5, yb + 1.5, HX1 - 0.3, -1.0, H + 0.3, 0.9, 3, over=0.3)
    # chimney, siding clad
    box(bm, HX0 + 0.6, -4.2, H - 1, HX0 + 1.9, -2.9, ridge + 1.6, 0)
    box(bm, HX0 + 0.5, -4.3, ridge + 1.6, HX0 + 2.0, -2.8, ridge + 1.75, 1)
    # downspouts
    for x in (HX0 + 0.25, HX1 - 0.25):
        box(bm, x - 0.04, 0.02, 0.05, x + 0.04, 0.09, H, 1)
    o = finish(bm, "house", [mat("siding_greige", (0.55, 0.52, 0.46)), mat("trim_white", (0.82, 0.82, 0.80), 0.4),
                             mat("glass_window", (0.02, 0.025, 0.03), 0.05), mat("roof_shingle", (0.32, 0.22, 0.16))],
               coll, bevel=0.006)
    return o


def build_neighbors(coll):
    bm = bmesh.new()
    # green house beyond the low fence, set forward of the yard
    x0, x1, y0, y1 = -17.0, -5.0, -9.0, 1.5
    H = 9.2
    box(bm, x0, y0, -0.3, x1, y1, H, 0)
    for zf in (0.9, 3.9, 6.8):
        for x in np.linspace(x0 + 1.5, x1 - 1.5, 5):
            window(bm, x, zf, 0.85, 1.4, y1)
    box(bm, x0 + 2, y1, 3.0, x1 - 3, y1 + 3.0, 3.2, 1)               # neighbor deck
    for x in np.linspace(x0 + 2, x1 - 3, 5):
        box(bm, x - 0.07, y1 + 2.9, 0, x + 0.07, y1 + 3.0, 4.1, 1)
    r = hip_roof(bm, x0, y0, x1, y1, H, 0.8, 3)
    box(bm, x1 - 2.0, -3, H - 1, x1 - 0.8, -1.8, r + 1.4, 0)
    # house on the deck side, partly visible beyond the gate
    box(bm, W + 6, -8.0, 0, W + 18, 2.5, 9.0, 4)
    for zf in (0.9, 3.9, 6.6):
        for x in np.linspace(W + 7.5, W + 16.5, 4):
            window(bm, x, zf, 0.85, 1.4, 2.5)
    hip_roof(bm, W + 6, -8.0, W + 18, 2.5, 9.0, 0.7, 3)
    return finish(bm, "neighbors", [mat("siding_sage", (0.45, 0.55, 0.45)), mat("trim_white", (0.82, 0.82, 0.8)),
                                    mat("siding_greige", (0.55, 0.52, 0.46)), mat("roof_shingle", (0.32, 0.22, 0.16)),
                                    mat("siding_greige", (0.55, 0.52, 0.46)), mat("glass_window", (0.02, 0.025, 0.03))], coll)


# ----------------------------------------------------------------------------- porch, deck, stairs
def railing_bars(bm, p0, p1, z0, h, mi_steel, n=5):
    p0, p1 = Vector(p0), Vector(p1)
    for k in range(n):
        z = z0 + 0.12 + k * (h - 0.2) / (n - 1)
        beam(bm, (p0.x, p0.y, p0.z + z), (p1.x, p1.y, p1.z + z), 0.022, 0.022, mi_steel)


def build_porch(coll):
    """Screened porch with gable + king-post truss, open landing, stairs. Mat slots:
    0 composite decking, 1 PT framing, 2 dark stained wood, 3 steel, 4 screen, 5 shingles, 6 ceiling wood, 7 concrete."""
    bm = bmesh.new()
    F = FLOOR
    x0, x1, y1 = PX0, PX1, PY1
    # concrete pad under porch
    box(bm, x0 - 0.2, 0, -0.10, x1 + 0.2, y1 + 0.1, 0.0, 7)
    # floor
    box(bm, x0, 0, F - 0.3, x1, y1, F - 0.03, 1)
    box(bm, x0 - 0.02, 0, F - 0.03, x1 + 0.02, y1 + 0.03, F, 0)
    # support posts (PT 6x6) and porch posts (dark)
    xs = np.linspace(x0, x1, 4)
    for x in xs:
        box(bm, x - 0.07, y1 - 0.14, 0.0, x + 0.07, y1, F - 0.3, 1)
        box(bm, x - 0.075, y1 - 0.15, F, x + 0.075, y1, F + 2.65, 2)
    for y in (y1 * 0.5,):
        for x in (x0, x1):
            box(bm, x - 0.07, y - 0.07, 0.0, x + 0.07, y + 0.07, F - 0.3, 1)
            box(bm, x - 0.075, y - 0.075, F, x + 0.075, y + 0.075, F + 2.65, 2)
    for x in (x0, x1):
        box(bm, x - 0.075, 0, F, x + 0.075, 0.15, F + 2.65, 2)
    # header beam
    box(bm, x0 - 0.1, y1 - 0.2, F + 2.55, x1 + 0.1, y1 + 0.02, F + 2.85, 2)
    for x in (x0, x1):
        box(bm, x - 0.09, 0, F + 2.55, x + 0.09, y1, F + 2.85, 2)
    # screens and lower black bars
    for a, b in zip(xs[:-1], xs[1:]):
        box(bm, a + 0.075, y1 - 0.08, F + 0.02, b - 0.075, y1 - 0.075, F + 2.55, 4)
        railing_bars(bm, (a + 0.075, y1 + 0.01, F), (b - 0.075, y1 + 0.01, F), 0, 0.95, 3, n=6)
    for x in (x0, x1):
        box(bm, x - 0.003, 0.15, F + 0.02, x + 0.003, y1 - 0.15, F + 2.55, 4)
    # ceiling (tongue and groove, visible through screens)
    box(bm, x0, 0, F + 2.84, x1, y1, F + 2.87, 6)
    # gable roof, ridge along y, gable faces the yard
    ov = 0.35
    gx0, gx1 = x0 - ov, x1 + ov
    xm = (x0 + x1) / 2
    zr = F + 2.85 + (x1 - x0) / 2 * 0.62
    ye = y1 + 0.45
    v = [bm.verts.new(p) for p in ((gx0, -0.2, F + 2.75), (xm, -0.2, zr + 0.2), (gx1, -0.2, F + 2.75),
                                   (gx0, ye, F + 2.75), (xm, ye, zr + 0.2), (gx1, ye, F + 2.75))]
    bm.faces.new((v[0], v[3], v[4], v[1])).material_index = 5
    bm.faces.new((v[1], v[4], v[5], v[2])).material_index = 5
    # gable fill (dark wood) and king-post truss
    g = [bm.verts.new(p) for p in ((x0, y1 + 0.2, F + 2.85), (x1, y1 + 0.2, F + 2.85), (xm, y1 + 0.2, zr))]
    bm.faces.new(g).material_index = 2
    for p0, p1 in (((x0 - 0.2, ye - 0.05, F + 2.8), (xm, ye - 0.05, zr + 0.18)), ((xm, ye - 0.05, zr + 0.18), (x1 + 0.2, ye - 0.05, F + 2.8))):
        beam(bm, p0, p1, 0.06, 0.25, 2)                                    # barge boards
    beam(bm, (x0, y1 + 0.27, F + 2.95), (x1, y1 + 0.27, F + 2.95), 0.14, 0.2, 2)       # tie beam
    beam(bm, (xm, y1 + 0.27, F + 2.95), (xm, y1 + 0.27, zr - 0.05), 0.14, 0.14, 2)      # king post
    for s in (-1, 1):
        beam(bm, (xm, y1 + 0.27, F + 3.15), (xm + s * (x1 - x0) * 0.3, y1 + 0.27, F + 2.95 + (zr - F - 2.95) * 0.42), 0.12, 0.12, 2)
    # open landing on the deck side
    lx0, lx1, ly0, ly1 = x1, x1 + 2.1, 1.0, y1 + 1.25
    box(bm, lx0, ly0, F - 0.3, lx1, ly1, F - 0.03, 1)
    box(bm, lx0, ly0, F - 0.03, lx1 + 0.02, ly1 + 0.02, F, 0)
    # walkway in front of porch to the stair top
    sw0 = y1 + 0.02
    for (px, py) in ((lx1, ly1), (lx1, ly0), (lx0 + 0.1, ly1)):
        box(bm, px - 0.07, py - 0.07, float(ground_z(px, py)) - 0.1, px + 0.07, py + 0.07, F - 0.3, 1)
    # landing railing: posts + bars, deck-side edge and front edge
    for p0, p1 in (((lx1, ly0, F), (lx1, ly1, F)), ((lx1, ly1, F), (lx0, ly1, F))):
        railing_bars(bm, p0, p1, 0, 0.95, 3, n=7)
        beam(bm, (p0[0], p0[1], F + 0.97), (p1[0], p1[1], F + 0.97), 0.14, 0.04, 0)    # cap
    for px, py in ((lx1, ly0), (lx1, ly1), (lx1, (ly0 + ly1) / 2), (lx0, ly1)):
        box(bm, px - 0.045, py - 0.045, F, px + 0.045, py + 0.045, F + 0.97, 3)
    # stairs: descend toward -x in front of the porch, from landing to patio
    nr = int(round(F / 0.18))
    rise = F / nr
    run = 0.27
    sy0, sy1 = y1 + 0.1, ly1
    sx_top = lx0
    for k in range(nr - 1):
        xa = sx_top - (k + 1) * run
        z = F - (k + 1) * rise
        box(bm, xa, sy0 + 0.04, z - 0.03, xa + run + 0.02, sy1 - 0.04, z, 0)
    bottom_x = sx_top - (nr - 1) * run
    for yy in (sy0 + 0.04, sy1 - 0.08):
        beam(bm, (sx_top, yy + 0.02, F - 0.12), (bottom_x - run, yy + 0.02, -0.05), 0.04, 0.28, 1)
    for yy in (sy0, sy1):
        top = Vector((sx_top, yy, F))
        bot = Vector((bottom_x - run * 0.5, yy, 0.0))
        railing_bars(bm, top, bot, 0, 0.92, 3, n=6)
        beam(bm, (top.x, yy, top.z + 0.95), (bot.x, yy, bot.z + 0.95), 0.05, 0.05, 3)
        for t in (0.0, 0.5, 1.0):
            p = top.lerp(bot, t)
            box(bm, p.x - 0.04, yy - 0.04, p.z - 0.05, p.x + 0.04, yy + 0.04, p.z + 0.96, 3)
    for t in (0.35, 0.7):
        p = Vector((sx_top, sy1, F)).lerp(Vector((bottom_x, sy1, 0)), t)
        box(bm, p.x - 0.07, sy1 - 0.07, 0, p.x + 0.07, sy1 + 0.07, p.z - 0.35, 1)
    mats = [mat("deck_composite", (0.30, 0.27, 0.24), 0.6), mat("wood_pt_pine", (0.55, 0.47, 0.33)),
            own_mat("wood_dark_stain", (0.07, 0.055, 0.045), 0.6), mat("steel_black", (0.03, 0.03, 0.03), 0.4),
            mat("screen_mesh", (0.05, 0.05, 0.05)), mat("roof_shingle", (0.32, 0.22, 0.16)),
            own_mat("ceiling_pine", (0.55, 0.40, 0.25), 0.5), mat("concrete_broom", (0.55, 0.53, 0.50))]
    o = finish(bm, "porch_deck", mats, coll, bevel=0.004)
    return o, dict(stair_bottom=(bottom_x - run, (sy0 + sy1) / 2), landing=((lx0 + lx1) / 2, (ly0 + ly1) / 2))


# ----------------------------------------------------------------------------- hardscape
def polygon_slab(bm, poly, z0, z1, mi):
    top = [bm.verts.new((p[0], p[1], z1)) for p in poly]
    bot = [bm.verts.new((p[0], p[1], z0)) for p in poly]
    bm.faces.new(top).material_index = mi
    f = bm.faces.new(list(reversed(bot)))
    f.material_index = mi
    n = len(poly)
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new((bot[i], bot[j], top[j], top[i])).material_index = mi


def circle(cx, cy, r, n=72):
    return [(cx + r * math.cos(2 * math.pi * k / n), cy + r * math.sin(2 * math.pi * k / n)) for k in range(n)]


def edging(bm, line, z_fn, mi, closed=True, w=0.1, h=0.06):
    pts = list(line) + ([line[0]] if closed else [])
    for a, b in zip(pts[:-1], pts[1:]):
        za = float(z_fn(*a))
        beam(bm, (a[0], a[1], za + h / 2), (b[0], b[1], float(z_fn(*b)) + h / 2), w, h, mi)


def build_hardscape(coll):
    """Paver patio over the old slab, paver fire-pit terrace, brick edging, cinder planter."""
    bm = bmesh.new()
    poly = [tuple(p) for p in PATIO]
    polygon_slab(bm, poly, -0.12, 0.02, 0)
    edging(bm, [p for p in poly if p[1] > 0.05], lambda x, y: 0.0, 1, closed=False, w=0.11, h=0.035)
    fl = _fire_level()
    fc = circle(FIRE[0], FIRE[1], FIRE[2])
    polygon_slab(bm, fc, fl - 0.15, fl + 0.02, 0)
    edging(bm, fc, lambda x, y: fl, 1, w=0.11, h=0.035)
    # cinder block planter at the stair foot (owner's build), two tiers, capped
    cx0, cy0 = PX0 - 2.0, PY1 - 0.55
    for (a, b, c, d, h) in ((cx0, cy0, cx0 + 1.9, cy0 + 1.3, 0.6), (cx0 - 0.9, cy0 + 0.35, cx0, cy0 + 1.3, 0.4)):
        for wall in ((a, b, c, b + 0.2), (a, d - 0.2, c, d), (a, b, a + 0.2, d), (c - 0.2, b, c, d)):
            box(bm, wall[0], wall[1], 0.02, wall[2], wall[3], h, 2)
        box(bm, a + 0.2, b + 0.2, 0.02, c - 0.2, d - 0.2, h - 0.08, 3)
    return finish(bm, "hardscape", [mat("paver_tumbled", (0.50, 0.45, 0.40)), mat("brick_edging", (0.40, 0.18, 0.12)),
                                    mat("flagstone", (0.48, 0.44, 0.40)), mat("soil_lawn", (0.12, 0.09, 0.06))], coll, bevel=0.003)


def build_pergola(coll):
    """Attached cedar pergola over the dining patio: 6x6 posts, doubled beams, 2x8 rafters, 2x2 purlins."""
    bm = bmesh.new()
    x0, x1, y1, h = HX0 + 1.6, HX0 + 6.4, 4.4, 3.05
    for x in (x0, x1):
        box(bm, x - 0.07, y1 - 0.07, 0.0, x + 0.07, y1 + 0.07, h, 0)
        box(bm, x - 0.11, y1 - 0.11, 0.0, x + 0.11, y1 + 0.11, 0.08, 0)             # post base trim
    for dy in (-0.09, 0.09):
        box(bm, x0 - 0.45, y1 + dy - 0.025, h - 0.25, x1 + 0.45, y1 + dy + 0.025, h, 0)  # doubled beam
    box(bm, x0 - 0.45, 0.02, h + 0.05, x1 + 0.45, 0.07, h + 0.25, 0)                 # ledger on the house
    x = x0 - 0.3
    while x <= x1 + 0.31:
        box(bm, x - 0.02, 0.07, h, x + 0.02, y1 + 0.55, h + 0.19, 0)                 # rafters
        x += 0.41
    y = 0.4
    while y < y1 + 0.5:
        box(bm, x0 - 0.45, y - 0.025, h + 0.19, x1 + 0.45, y + 0.025, h + 0.24, 0)  # purlins
        y += 0.3
    return finish(bm, "pergola", [own_mat("cedar_stain", (0.36, 0.21, 0.11), 0.6)], coll, bevel=0.004)


def build_lounge(coll):
    """Outdoor sectional, coffee table and rug under the screened porch."""
    bm = bmesh.new()
    x0, y0 = PX0 + 0.5, 0.6
    L, Dp, seat = 2.6, 0.9, 0.42
    # L-shaped sectional: frame (1), cushions (0)
    for (a, b, c, d) in ((x0, y0, x0 + L, y0 + Dp), (x0, y0 + Dp, x0 + Dp, y0 + Dp + 1.3)):
        box(bm, a, b, 0.0, c, d, 0.08, 1)
        box(bm, a + 0.03, b + 0.03, 0.08, c - 0.03, d - 0.03, seat, 0)
    box(bm, x0, y0, seat, x0 + L, y0 + 0.2, 0.78, 0)                                   # back
    box(bm, x0, y0, seat, x0 + 0.2, y0 + Dp + 1.3, 0.78, 0)
    box(bm, x0 + L - 0.18, y0 + 0.2, seat, x0 + L, y0 + Dp, 0.62, 0)                   # arm
    box(bm, x0 + 0.2, y0 + Dp + 1.12, seat, x0 + Dp, y0 + Dp + 1.3, 0.62, 0)
    for k in range(3):                                                                  # throw pillows
        px = x0 + 0.5 + k * 0.75
        box(bm, px, y0 + 0.2, seat, px + 0.42, y0 + 0.32, seat + 0.4, 3)
    tx, ty = x0 + 1.5, y0 + 1.75
    box(bm, tx - 0.55, ty - 0.35, 0.0, tx + 0.55, ty + 0.35, 0.4, 2)                    # teak coffee table
    box(bm, x0 + 0.6, y0 + 0.8, 0.002, x0 + 2.9, y0 + 2.6, 0.012, 4)                     # rug
    return finish(bm, "lounge", [own_mat("cushion_canvas", (0.70, 0.66, 0.58), 0.92), mat("steel_black", (0.03, 0.03, 0.03), 0.4),
                                 mat("teak", (0.45, 0.28, 0.15)), own_mat("pillow_slate", (0.16, 0.22, 0.27), 0.9),
                                 own_mat("rug_jute", (0.42, 0.36, 0.27), 0.95)], coll, bevel=0.012)


def stepping_stone_spots(line, spacing=0.62, seed=3):
    rng = random.Random(seed)
    seg = np.linalg.norm(np.diff(line, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    out = []
    s = 0.3
    while s < cum[-1] - 0.2:
        i = int(np.searchsorted(cum, s) - 1)
        i = max(0, min(i, len(seg) - 1))
        t = (s - cum[i]) / seg[i]
        p = line[i] + (line[i + 1] - line[i]) * t
        d = (line[i + 1] - line[i]) / seg[i]
        out.append((float(p[0]) + rng.uniform(-0.06, 0.06), float(p[1]) + rng.uniform(-0.06, 0.06), math.atan2(d[1], d[0]) + rng.uniform(-0.3, 0.3)))
        s += spacing + rng.uniform(-0.05, 0.05)
    return out


def terrain_z_at(x, y):
    return float(zones(np.array([x]), np.array([y]))["z"][0])


# ----------------------------------------------------------------------------- sun, sky, cameras
def setup_world(sun_elev=52.0, sun_azim=-62.0, strength=1.0, dusk=False):
    sc = bpy.context.scene
    w = bpy.data.worlds.get("sky") or bpy.data.worlds.new("sky")
    sc.world = w
    nt = w.node_tree
    nt.nodes.clear()
    sky = nt.nodes.new("ShaderNodeTexSky")
    sky.sky_type = "MULTIPLE_SCATTERING"
    sky.sun_disc = False
    sky.sun_elevation = math.radians(sun_elev if not dusk else -1.0)   # blue hour: sun just below the horizon
    sky.sun_rotation = math.radians(sun_azim)
    sky.altitude = 300
    sky.air_density = 1.0
    sky.aerosol_density = 1.6
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = (0.35 if not dusk else 1.0) * strength
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(sky.outputs[0], bg.inputs[0])
    nt.links.new(bg.outputs[0], out.inputs[0])
    sun = bpy.data.objects.get("sun")
    if not sun:
        ld = bpy.data.lights.new("sun", "SUN")
        sun = bpy.data.objects.new("sun", ld)
        sc.collection.objects.link(sun)
    sun.data.angle = math.radians(0.6)
    sun.data.energy = (5.0 if not dusk else 0.0) * strength
    sun.data.color = (1.0, 0.88, 0.72)   # late-afternoon warmth
    # sun_rotation measured from +y toward +x in sky; align the lamp the same way
    el, az = math.radians(sun_elev), math.radians(sun_azim)
    d = Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))
    sun.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
    return sun


def add_camera(name, loc, target, lens=18.0, coll=None):
    cd = bpy.data.cameras.get(name) or bpy.data.cameras.new(name)
    cd.lens = lens
    cd.sensor_width = 36
    cd.clip_start = 0.05
    cd.clip_end = 400
    o = bpy.data.objects.get(name) or bpy.data.objects.new(name, cd)
    if o.name not in bpy.context.scene.collection.objects and (coll is None or o.name not in coll.objects):
        (coll or bpy.context.scene.collection).objects.link(o)
    o.location = loc
    o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    return o


def cameras(coll, porch_info):
    lx, ly = porch_info["landing"]
    eye = 1.6
    cams = {}
    # 1. From the deck landing, like the owner's photos 5 and 6
    cams["deck"] = add_camera("cam_deck", (lx - 0.3, PY1 + 1.1, FLOOR + 1.6), (W * 0.30, D * 0.92, 0.4), 15, coll)
    # 2. From the patio corner at the green end, like photo 3 and the ChatGPT views
    p = (HX0 + 2.4, 5.5)
    cams["patio"] = add_camera("cam_patio", (*p, 0.02 + eye), (W * 0.78, D * 0.8, 1.0), 16, coll)
    # 3. From the back corner looking at the house, like photo 2
    p = (W * 0.56, D - 4.7)
    cams["back"] = add_camera("cam_back", (*p, terrain_z_at(*p) + eye), (W * 0.45, 0.0, 3.2), 15, coll)
    # 4. From the deck-end of the lawn looking down its length to the rain garden
    p = (18.5, 13.1)
    cams["lawn"] = add_camera("cam_lawn", (*p, terrain_z_at(*p) + eye), (1.0, D - 3.2, 0.5), 16, coll)
    # 5. Orthographic top-down plan: exact scale, 1 px = known size
    cd = bpy.data.cameras.get("cam_plan") or bpy.data.cameras.new("cam_plan")
    cd.type = "ORTHO"
    cd.ortho_scale = W + 4.0
    cd.clip_end = 200
    o = bpy.data.objects.get("cam_plan") or bpy.data.objects.new("cam_plan", cd)
    if o.name not in coll.objects:
        coll.objects.link(o)
    o.location = (W / 2, D / 2 - 1.5, 60)
    o.rotation_euler = (0, 0, 0)
    cams["plan"] = o
    return cams


def build_all():
    coll = bpy.data.collections.new("site")
    bpy.context.scene.collection.children.link(coll)
    out = {}
    out["terrain"] = build_terrain(coll)
    out["surround"] = build_surround(coll)
    out["fences"] = build_fences(coll)
    out["house"] = build_house(coll)
    out["neighbors"] = build_neighbors(coll)
    out["porch"], info = build_porch(coll)
    out["hardscape"] = build_hardscape(coll)
    out["pergola"] = build_pergola(coll)
    out["lounge"] = build_lounge(coll)
    out["cams"] = cameras(coll, info)
    out["porch_info"] = info
    return out
