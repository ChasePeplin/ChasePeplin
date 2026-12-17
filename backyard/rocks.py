"""Real-geometry rocks for the backyard scene: cobbles, boulders, flagstones, and a
Geometry Nodes cobble scatter for dry creek beds. Blender 5.x.

All make_* functions link the object to `collection` (default: the scene's master
collection) and put the origin at the ground-contact centre (boulders are sunk ~8%).
"""
import math
import os
import random

import bpy
import bmesh  # noqa: E402  (bmesh needs bpy imported first in module mode)
from mathutils import Vector, noise as mn

import materials


def _finish(name, bm, mat, collection, smooth_angle=None):
    for f in bm.faces:
        f.smooth = True
    if smooth_angle is not None:
        for e in bm.edges:
            if len(e.link_faces) == 2 and e.calc_face_angle(0.0) > smooth_angle:
                e.smooth = False
    bm.normal_update()
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(materials.get(mat))
    ob = bpy.data.objects.new(name, me)
    (collection or bpy.context.scene.collection).objects.link(ob)
    return ob


def _ground_and_fit(bm, size, sink=0.0):
    """Scale so longest horizontal axis == size, centre xy, base at z=-sink*height."""
    xs = [v.co.x for v in bm.verts]
    ys = [v.co.y for v in bm.verts]
    zs = [v.co.z for v in bm.verts]
    ext = max(max(xs) - min(xs), max(ys) - min(ys))
    k = size / ext
    cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    h = (max(zs) - min(zs)) * k
    for v in bm.verts:
        v.co.x = (v.co.x - cx) * k
        v.co.y = (v.co.y - cy) * k
        v.co.z = (v.co.z - min(zs)) * k - sink * h


def make_cobble(seed, size=0.12, collection=None):
    rng = random.Random(seed)
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=4, radius=0.5)
    b, c = rng.uniform(0.62, 0.88), rng.uniform(0.40, 0.62)
    boxy = rng.uniform(0.0, 0.35)
    o = Vector((rng.uniform(0, 100), rng.uniform(0, 100), rng.uniform(0, 100)))
    for v in bm.verts:
        p = v.co.normalized()
        # super-ellipsoid style squaring so cobbles are not perfect ellipsoids
        sq = 1.0 - boxy * (p.x ** 4 + p.y ** 4 + p.z ** 4 - 0.6)
        q = Vector((p.x, p.y * b, p.z * c)) * 0.5 * sq
        d = 1.0 + 0.10 * mn.noise(p * 1.6 + o) + 0.035 * mn.noise(p * 5.0 + o) + 0.008 * mn.noise(p * 18.0 + o)
        q *= d
        q.z = max(q.z, -0.30 * c * (1.0 + 0.2 * mn.noise(p * 3 + o)))   # slightly flattened bottom
        v.co = q
    _ground_and_fit(bm, size)
    return _finish("cobble_%d" % seed, bm, "river_rock", collection)


def make_boulder(seed, size=0.7, collection=None):
    rng = random.Random(seed)
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=5, radius=1.0)
    planes = []
    for _ in range(rng.randint(9, 13)):
        n = Vector((rng.gauss(0, 1), rng.gauss(0, 1), abs(rng.gauss(0, 0.8)) - 0.1)).normalized()
        planes.append((n, rng.uniform(0.62, 0.86)))
    cracks = []
    for _ in range(2):
        n = Vector((rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 0.6))).normalized()
        cracks.append((n, rng.uniform(-0.3, 0.3)))
    b, c = rng.uniform(0.72, 0.95), rng.uniform(0.55, 0.78)
    o = Vector((rng.uniform(0, 100), rng.uniform(0, 100), rng.uniform(0, 100)))
    base = -rng.uniform(0.40, 0.55)
    for v in bm.verts:
        p = v.co.copy()
        for n, d in planes:                      # fracture facets: project onto cutting planes
            t = p.dot(n)
            if t > d:
                p -= n * (t - d)
        for n, d in cracks:                      # narrow fracture grooves
            t = abs(p.dot(n) - d)
            if t < 0.03:
                p -= p.normalized() * (0.03 - t) * 0.9
        p.z = max(p.z, base + 0.02 * mn.noise(p * 4 + o))       # flat-ish base
        p = Vector((p.x, p.y * b, p.z * c))
        rough = 1.0 + 0.035 * mn.noise(p * 3.0 + o) + 0.015 * mn.noise(p * 11.0 + o) + 0.005 * mn.noise(p * 40.0 + o)
        v.co = p * rough
    _ground_and_fit(bm, size, sink=0.09)
    return _finish("boulder_%d" % seed, bm, "granite_boulder", collection, math.radians(55))


def _seg_dist(p, a, b):
    ab = b - a
    t = max(0.0, min(1.0, (p - a).dot(ab) / ab.length_squared))
    return (p - (a + ab * t)).length


def make_flagstone(seed, size=0.6, thickness=0.05, collection=None):
    rng = random.Random(seed)
    n = rng.randint(6, 9)
    ang = sorted(rng.uniform(0, 2 * math.pi) for _ in range(n))
    ang = [(i / n) * 2 * math.pi + rng.uniform(-0.28, 0.28) * (2 * math.pi / n) * 2 for i in range(n)]
    sy = rng.uniform(0.65, 0.92)
    rot = rng.uniform(0, math.pi)
    pts = []
    for a in ang:
        r = rng.uniform(0.72, 1.0)
        x, y = math.cos(a) * r, math.sin(a) * r * sy
        pts.append(Vector((x * math.cos(rot) - y * math.sin(rot), x * math.sin(rot) + y * math.cos(rot))))
    ext = max(max(p.x for p in pts) - min(p.x for p in pts), max(p.y for p in pts) - min(p.y for p in pts))
    pts = [p * (size / ext) for p in pts]
    bm = bmesh.new()
    face = bm.faces.new([bm.verts.new((p.x, p.y, 0)) for p in pts])
    bmesh.ops.triangulate(bm, faces=[face])
    ret = bmesh.ops.extrude_face_region(bm, geom=list(bm.faces))
    top_v = [g for g in ret["geom"] if isinstance(g, bmesh.types.BMVert)]
    bmesh.ops.translate(bm, vec=(0, 0, thickness), verts=top_v)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=max(6, int(size / 0.03)), use_grid_fill=True)
    o = rng.uniform(0, 100)
    rim = 0.028
    chipmax = thickness * 0.30
    segs = [(pts[i], pts[(i + 1) % n]) for i in range(n)]
    for v in bm.verts:
        p2 = Vector((v.co.x, v.co.y))
        d = min(_seg_dist(p2, a, b) for a, b in segs)
        z = v.co.z
        edge_w = max(0.0, 1.0 - d / 0.012)
        if edge_w > 0:      # wobbly outline
            v.co.x += 0.007 * edge_w * mn.noise(Vector((v.co.x * 25, v.co.y * 25, o)))
            v.co.y += 0.007 * edge_w * mn.noise(Vector((v.co.x * 25 + 7, v.co.y * 25, o)))
        if d < rim:         # chipped / broken top edge
            k = (1.0 - d / rim) ** 2 * (0.4 + 0.6 * (0.5 + 0.5 * mn.noise(Vector((v.co.x * 14, v.co.y * 14, o + 3)))))
            v.co.z = z - chipmax * k * (z / thickness) ** 3
        # natural cleft/riven top surface
        t = z / thickness
        v.co.z += t * (0.0035 * mn.noise(Vector((v.co.x * 7, v.co.y * 7, o))) +
                       0.0012 * mn.noise(Vector((v.co.x * 28, v.co.y * 28, o + 9))))
        # bottom rough
        v.co.z += (1 - t) * 0.003 * mn.noise(Vector((v.co.x * 9, v.co.y * 9, o + 5)))
        if v.co.z < 0.0:
            v.co.z *= 0.2
    xs = [v.co.x for v in bm.verts]
    ys = [v.co.y for v in bm.verts]
    cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    for v in bm.verts:
        v.co.x -= cx
        v.co.y -= cy
    return _finish("flagstone_%d" % seed, bm, "flagstone", collection, math.radians(50))


def cobble_collection(count=12, seed=0, base_size=0.12):
    """Collection of cobble variants (not linked to any scene: hidden, instancing source)."""
    name = "cobbles_s%d_n%d" % (seed, count)
    col = bpy.data.collections.get(name)
    if col is not None:
        return col
    col = bpy.data.collections.new(name)
    for i in range(count):
        ob = make_cobble(seed * 1000 + i, base_size * random.Random(seed * 1000 + i).uniform(0.9, 1.1),
                         collection=col)
        ob.name = "%s_%02d" % (name, i)
    return col


def _build_fill_group(name, mask_attribute, density, seed, size_range, count, base_size):
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = ng.nodes, ng.links

    def node(t, ins=None, **props):
        nd = N.new(t)
        for k, v in props.items():
            setattr(nd, k, v)
        for k, v in (ins or {}).items():
            if isinstance(k, tuple):          # (name, socket type) for nodes with duplicate names
                k = [s for s in nd.inputs if s.name == k[0] and s.type == k[1]][0]
            else:
                k = nd.inputs[k]
            if isinstance(v, bpy.types.NodeSocket):
                L.new(v, k)
            else:
                k.default_value = v
        return nd

    gin = node("NodeGroupInput")
    gout = node("NodeGroupOutput")
    attr = node("GeometryNodeInputNamedAttribute", {"Name": mask_attribute}, data_type="FLOAT")
    sel = node("FunctionNodeCompare", data_type="FLOAT", operation="GREATER_THAN")
    L.new(attr.outputs["Attribute"], sel.inputs[0])
    sel.inputs[1].default_value = 0.5
    coll = node("GeometryNodeCollectionInfo", {"Separate Children": True, "Reset Children": True},
                transform_space="RELATIVE")
    lo, hi = size_range
    q = lambda f: lo + f * (hi - lo)
    layers = [  # (size_lo, size_hi, density_mult)
        (q(0.55), hi, 1.0),
        (q(0.20), q(0.55), 2.0),
        (0.45 * lo, q(0.20), 4.0),
    ]
    join = node("GeometryNodeJoinGeometry")
    L.new(gin.outputs[0], join.inputs[0])
    placed = []          # (points socket, mean size)
    for li, (slo, shi, dm) in enumerate(layers):
        mean = 0.5 * (slo + shi)
        dist = node("GeometryNodeDistributePointsOnFaces",
                    {"Mesh": gin.outputs[0], "Selection": sel.outputs[0], "Distance Min": 0.62 * mean,
                     "Density Max": density * dm, "Seed": seed + li * 17},
                    distribute_method="POISSON")
        pts = dist.outputs["Points"]
        for prev, pmean in placed:   # drop points that would overlap larger cobbles already placed
            prox = node("GeometryNodeProximity", {"Geometry": prev}, target_element="POINTS")
            thr = node("ShaderNodeMath", {0: prox.outputs["Distance"], 1: 0.40 * (mean + pmean)}, operation="LESS_THAN")
            dele = node("GeometryNodeDeleteGeometry", {"Geometry": pts, "Selection": thr.outputs[0]}, domain="POINT")
            pts = dele.outputs[0]
        # per-point random scale + sink
        rs = node("FunctionNodeRandomValue", {("Min", "VALUE"): slo / base_size, ("Max", "VALUE"): shi / base_size,
                                                  "Seed": seed + li * 31 + 1},
                  data_type="FLOAT")
        scale = [o for o in rs.outputs if o.type == "VALUE"][0]
        sink = node("ShaderNodeMath", {0: scale, 1: -0.045 * base_size}, operation="MULTIPLY")
        off = node("ShaderNodeCombineXYZ", {"Z": sink.outputs[0]})
        sp = node("GeometryNodeSetPosition", {"Geometry": pts, "Offset": off.outputs[0]})
        rv = node("FunctionNodeRandomValue", {("Min", "VECTOR"): (-0.22, -0.22, 0.0), ("Max", "VECTOR"): (0.22, 0.22, 2 * math.pi),
                                                "Seed": seed + li * 53 + 2}, data_type="FLOAT_VECTOR")
        vec = [o for o in rv.outputs if o.type == "VECTOR"][0]
        eul = node("FunctionNodeEulerToRotation", {"Euler": vec})
        ri = node("FunctionNodeRandomValue", {("Min", "INT"): 0, ("Max", "INT"): max(count - 1, 0), "Seed": seed + li * 71 + 3},
                  data_type="INT")
        idx = [o for o in ri.outputs if o.type == "INT"][0]
        sv = node("ShaderNodeCombineXYZ", {"X": scale, "Y": scale, "Z": scale})
        inst = node("GeometryNodeInstanceOnPoints",
                    {"Points": sp.outputs[0], "Instance": coll.outputs[0], "Pick Instance": True,
                     "Instance Index": idx, "Rotation": eul.outputs[0], "Scale": sv.outputs[0]})
        L.new(inst.outputs[0], join.inputs[0])
        placed.append((pts, mean))
        # keep join order: points of this layer are used for proximity of the next layers
    L.new(join.outputs[0], gout.inputs[0])
    return ng, coll


def add_cobble_fill(target, mask_attribute="creek", density=180.0, seed=0, size_range=(0.05, 0.22),
                    count=12):
    """Geometry Nodes modifier: keep `target` mesh, scatter cobbles where point attribute
    `mask_attribute` > 0.5 (three Poisson-disk layers: big, medium, small fill)."""
    col = cobble_collection(count, seed)
    ng, coll = _build_fill_group("CobbleFill_%s_%d" % (target.name, seed), mask_attribute, density, seed,
                                 size_range, count, 0.12)
    coll.inputs["Collection"].default_value = col
    mod = target.modifiers.new("CobbleFill", "NODES")
    mod.node_group = ng
    return mod


# ---------------------------------------------------------------------------
def _selftest(res=(960, 540), samples=64, out=None, cam=None):
    here = os.path.dirname(os.path.abspath(__file__))
    out = out or os.path.join(here, "previews", "rocks.png")
    sc = bpy.context.scene
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    L, Wd = 3.0, 2.4
    nx, ny = 150, 120

    def smooth(t):
        t = max(0.0, min(1.0, t))
        return t * t * (3 - 2 * t)

    def yc(x):
        return 0.18 * math.sin(2.2 * x + 0.4) + 0.07 * math.sin(5.1 * x)

    def hw(x):
        return 0.55 + 0.08 * math.sin(3.0 * x + 1.0)

    stones = [(0.15 + 0.03 * k, y + (yc(0.15) if abs(y) < 0.6 else 0.0)) for k, y in
              enumerate((-0.82, -0.42, 0.0, 0.42, 0.82))]
    verts, mask = [], []
    for j in range(ny + 1):
        for i in range(nx + 1):
            x = -L / 2 + L * i / nx
            y = -Wd / 2 + Wd * j / ny
            d = abs(y - yc(x)) - hw(x)
            m = 1.0 - smooth(d / 0.06 + 0.5)
            if min(math.hypot(x - sx, y - sy) for sx, sy in stones) < 0.2:
                m = 0.0      # keep cobbles out from under the stepping stones
            mask.append(m)
            z = -0.04 * m + 0.035 * smooth((d - 0.0) / 0.5) * (1 if d > 0 else 0) + 0.006 * mn.noise(Vector((x * 6, y * 6, 1)))
            verts.append((x, y, z))
    faces = [(j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i)
             for j in range(ny) for i in range(nx)]
    me = bpy.data.meshes.new("ground")
    me.from_pydata(verts, [], faces)
    me.update()
    a = me.attributes.new("creek", "FLOAT", "POINT")
    a.data.foreach_set("value", mask)
    me.materials.append(materials.get("soil_lawn"))     # dark bed visible between cobbles
    me.materials.append(materials.get("red_clay"))      # banks
    for p in me.polygons:
        p.use_smooth = True
        p.material_index = 0 if sum(mask[v] for v in p.vertices) > 2.0 else 1
    g = bpy.data.objects.new("ground", me)
    sc.collection.objects.link(g)
    add_cobble_fill(g, "creek", density=180.0, seed=3)
    for (x, y, s, sd) in ((-1.0, 0.95, 0.75, 1), (0.55, -0.95, 0.55, 2), (1.2, 0.85, 0.65, 3)):
        ob = make_boulder(sd, s)
        ob.location = (x, y, 0.02)
        ob.rotation_euler.z = sd * 1.7
    for k, y in enumerate((-0.82, -0.42, 0.0, 0.42, 0.82)):
        ob = make_flagstone(10 + k, 0.36 + 0.04 * (k % 3), 0.05)
        ob.location = (stones[k][0], stones[k][1], 0.0)
        ob.rotation_euler.z = k * 0.9
    materials._sky(sc)
    cd = bpy.data.cameras.new("cam")
    cd.lens = 32
    co = bpy.data.objects.new("cam", cd)
    sc.collection.objects.link(co)
    if cam:
        co.location, co.rotation_euler = cam
    else:
        co.location = (1.7, -2.2, 1.05)
        co.rotation_euler = (Vector((0.2, 0.1, 0.0)) - co.location).to_track_quat("-Z", "Y").to_euler()
    sc.camera = co
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.resolution_percentage = 100
    sc.view_settings.view_transform = "AgX"
    sc.render.filepath = out
    bpy.ops.render.render(write_still=True)
    print("wrote", out)


if __name__ == "__main__":
    _selftest()
